import os, gc, math, csv, json, shutil, random, platform
from pathlib import Path

os.environ.setdefault("XFORMERS_FORCE_DISABLE_TRITON", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import cv2
import torch
import numpy as np
from PIL import Image
from scipy.stats import entropy
from diffusers import StableVideoDiffusionPipeline

torch.manual_seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

MODEL_ID = "stabilityai/stable-video-diffusion-img2vid-xt"
IMG_DIR  = Path("WesImages")
OUT_DIR  = Path("outputs/svd_xt_pf");      OUT_DIR.mkdir(parents=True, exist_ok=True)
AN_DIR   = Path("outputs/activation_pf");  AN_DIR.mkdir(parents=True, exist_ok=True)

NUM_FRAMES, FPS      = 16, 4
H, W                 = 576, 1024
STEPS                = 25
DECODE_CH            = 1
TARGET_DURATION      = 6
OVERLAP_FRAMES       = 4
RUNS_PER_IMAGE       = 5
PIN_ALPHA            = 0.30
PIN_MODE             = "pixel"
VARIANT              = "all"
RUN_BASELINE = False

WANTED = [
    "mid_block.resnets.0.conv1", "mid_block.resnets.1.conv2",
    "up_blocks.1.resnets.1.conv2", "up_blocks.2.resnets.1.conv2",
    "up_blocks.3.resnets.1.conv2", "conv_out",
    "decoder.conv_in", "decoder.mid_block.resnets.0.conv1"
]
TOP_CHANNELS = 500

def hue_entropy(h):
    hist, _ = np.histogram(h, bins=36, range=(0, 180))
    return float(entropy(hist + 1e-6, base=2) / np.log2(36))

def colourfulness(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb  = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))

def warmth_ratio(h):
    warm = np.count_nonzero((h >= 15) & (h <= 35))
    teal = np.count_nonzero((h >= 90) & (h <= 110))
    return float(warm) / (teal + 1e-6)

class FixedActivationTracker:
    def __init__(self): self.activations, self.hooks, self.logged = {}, [], set()
    def hook_fn(self, lname):
        def _hook(_m, _i, out):
            if lname in self.logged or not torch.is_tensor(out): return
            with torch.no_grad():
                rec = {"shape": list(out.shape),
                       "mean": float(out.mean()), "std": float(out.std()),
                       "max": float(out.max()),   "min": float(out.min())}
                if out.ndim >= 3:
                    ch = (out.mean(dim=[0,3,4]) if out.ndim==5 else out.mean(dim=[0,2,3])).cpu()
                    k  = min(TOP_CHANNELS, ch.numel()); idx = torch.topk(ch.abs(), k).indices
                    rec["top_channels"], rec["top_values"] = idx.tolist(), ch[idx].tolist()
                    if out.ndim == 5:
                        pf = out.mean(dim=[3,4]).squeeze(0).cpu()
                    elif out.ndim == 4 and out.shape[0] > 1:
                        pf = out.mean(dim=[2,3]).cpu().T
                    else:
                        pf = None
                    if pf is not None: rec["per_frame_means"] = pf.tolist()
                self.activations[lname] = [rec]; self.logged.add(lname)
        return _hook
    def register(self, pipe):
        for n,m in pipe.unet.named_modules():
            if any(w in n for w in WANTED): self.hooks.append(m.register_forward_hook(self.hook_fn(f"unet.{n}")))
        for n,m in pipe.vae.named_modules():
            if n in WANTED: self.hooks.append(m.register_forward_hook(self.hook_fn(f"vae.{n}")))
        print(f"Hooks registered: {len(self.hooks)}")
    def reset(self): self.activations.clear(); self.logged.clear()
    def dump(self, tag):
        (AN_DIR/f"{tag}_analysis.json").write_text(json.dumps(self.activations, indent=2))
        for lname, recs in self.activations.items():
            rec = recs[0]
            if "per_frame_means" not in rec: continue
            pf = rec["per_frame_means"]; C, T = len(pf), len(pf[0])
            rows = [{"frame": t, **{f"ch{c}": pf[c][t] for c in range(C)}} for t in range(T)]
            clean = lname.replace(".", "_").replace("/", "_")
            with open(AN_DIR/f"{tag}_{clean}_channels.csv", "w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        return list(self.activations.keys())
    def remove(self): [h.remove() for h in self.hooks]; self.hooks.clear()

def configure_attention(pipe):
    try:
        from diffusers.models.attention_processor import AttnProcessor2_0
        pipe.unet.set_attn_processor(AttnProcessor2_0())
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "set_attn_processor"):
            pipe.vae.set_attn_processor(AttnProcessor2_0())
        print("   attention: SDPA")
    except Exception:
        pipe.enable_attention_slicing(1); print("   attention: sliced")

def build_pipe():
    pipe = StableVideoDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=DTYPE)
    if DEVICE == "cuda":
        try: pipe.enable_model_cpu_offload()
        except Exception: pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(DEVICE)
    if hasattr(pipe.vae, "enable_slicing"): pipe.vae.enable_slicing()
    if hasattr(pipe.vae, "enable_tiling"):  pipe.vae.enable_tiling()
    configure_attention(pipe)
    return pipe

pipe = build_pipe()
tracker = FixedActivationTracker(); tracker.register(pipe)

def svd_frames(o): return o["frames"] if isinstance(o, dict) else o.frames

class FreezePin:
    def __init__(self, pipe, still_for_probe: Image.Image):
        self.pipe = pipe
        self.frozen_act_cpu = None
        self._probe(still_for_probe)
        self._rep_cache_cpu = {}

    def _probe(self, im):
        im_small = im.resize((W//2, H//2), Image.LANCZOS)
        def cap(_m,_i,out):
            if self.frozen_act_cpu is None:
                f0 = out[:,:,0] if out.ndim==5 else out
                self.frozen_act_cpu = f0.detach().to("cpu", torch.float16).contiguous()
        h = self.pipe.unet.conv_out.register_forward_hook(cap)
        with torch.inference_mode():
            _ = self.pipe(image=im_small, num_frames=2, num_inference_steps=1,
                          output_type="pil", fps=FPS, decode_chunk_size=1,
                          generator=torch.Generator(device="cpu").manual_seed(0))
        h.remove()
        if self.frozen_act_cpu is None:
            raise RuntimeError("Failed to capture conv_out frame-0 activation")
        print(f"   captured conv_out (CPU): {tuple(self.frozen_act_cpu.shape)}")

    @torch.no_grad()
    def _cpu_resized(self, out):
        key = (tuple(out.shape), str(out.dtype))
        if key in self._rep_cache_cpu: return self._rep_cache_cpu[key]
        tpl = self.frozen_act_cpu
        if tpl.shape[0] != out.shape[0]:
            r = math.ceil(out.shape[0]/tpl.shape[0]); tpl = tpl.repeat(r,1,1,1)[:out.shape[0]]
        if tpl.shape[-2:] != out.shape[-2:]:
            t32 = tpl.to(dtype=torch.float32, device="cpu")
            t32 = torch.nn.functional.interpolate(t32, size=out.shape[-2:], mode="bilinear", align_corners=False)
            tpl = t32.to(dtype=torch.float16)
        try: tpl = tpl.pin_memory()
        except Exception: pass
        self._rep_cache_cpu[key] = tpl.contiguous()
        return self._rep_cache_cpu[key]

    def freeze_hook(self):
        @torch.no_grad()
        def _h(_m,_i,out):
            rep_cpu = self._cpu_resized(out)
            out.copy_(rep_cpu, non_blocking=True)
            return out
        return _h

    def pin_hook_conv(self, alpha):
        @torch.no_grad()
        def _h(_m,_i,out):
            rep_cpu = self._cpu_resized(out)
            out.mul_(1 - alpha).add_(rep_cpu, alpha=alpha)
            return out
        return _h

def generate_variant_frames(img: Image.Image, hook=None):
    """
    Returns list[PIL.Image] frames across clips to reach TARGET_DURATION.
    """
    handle = pipe.unet.conv_out.register_forward_hook(hook) if hook is not None else None
    frames_all, clips = [], math.ceil(TARGET_DURATION / (NUM_FRAMES / FPS))
    try:
        for c in range(clips):
            tracker.reset()
            with torch.inference_mode():
                out = pipe(
                    image=img, num_frames=NUM_FRAMES, num_inference_steps=STEPS,
                    decode_chunk_size=DECODE_CH, output_type="pil", fps=FPS,
                    generator=torch.Generator(device="cpu").manual_seed(random.randint(0, 2**31-1)),
                    motion_bucket_id=30 + 10*c
                )
            vid = svd_frames(out)[0]
            frames_all.extend(vid if c==0 else vid[OVERLAP_FRAMES:])
            img = vid[-1]
            del out, vid; gc.collect()
    finally:
        if handle is not None: handle.remove()
    return frames_all

def compute_and_save_metrics(frames, csv_path):
    feats = []
    for t, fr in enumerate(frames):
        rgb  = np.array(fr.convert("RGB"))
        hsv  = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hls  = cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        feats.append({
            "frame": t,
            "saturation"   : float(hsv[...,1].mean()/255),
            "luminosity"   : float(hls[...,1].mean()/255),
            "contrast"     : float(gray.std()/255),
            "colourfulness": colourfulness(rgb),
            "hue_entropy"  : hue_entropy(hsv[...,0]),
            "warmth_ratio" : warmth_ratio(hsv[...,0]),
            "sharpness"    : float(cv2.Laplacian(gray, cv2.CV_32F).var()),
            "dyn_range"    : float(np.percentile(gray,95)-np.percentile(gray,5))/255
        })
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, feats[0].keys()); w.writeheader(); w.writerows(feats)

def save_video(frames, mp4_path):
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, FPS, (W, H))
    for fr in frames:
        rgb = np.array(fr.convert("RGB"))
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()

def run_one_image(fp: Path):
    base_img = Image.open(fp).convert("RGB")
    ar, tr = base_img.width/base_img.height, W/H
    nw, nh = (W, int(W/ar)) if ar>tr else (int(H*ar), H)
    base_img = base_img.resize((nw, nh), Image.LANCZOS)
    l, t = (nw-W)//2, (nh-H)//2
    base_img = base_img.crop((l, t, l+W, t+H))

    controller = FreezePin(pipe, base_img) if VARIANT in ("freeze","pin","all") else None

    to_run = (
    [VARIANT] if VARIANT in ("baseline", "freeze", "pin")
    else (["freeze", "pin"] if not RUN_BASELINE else ["baseline", "freeze", "pin"])
)

    for run in range(1, RUNS_PER_IMAGE+1):
        tag_root = f"{fp.stem}_run{run}"
        for var in to_run:
            tag = f"{tag_root}__{var}"
            cdir = OUT_DIR / tag
            shutil.rmtree(cdir, True); (cdir/"frames").mkdir(parents=True, exist_ok=True)
            base_img.save(cdir/"keyframe.png")
            print(f"\n🖼  {tag}")

            if var == "baseline":
                frames = generate_variant_frames(base_img, hook=None)
            elif var == "freeze":
                frames = generate_variant_frames(base_img, hook=controller.freeze_hook())
            elif var == "pin":
                if PIN_MODE == "conv":
                    frames = generate_variant_frames(base_img, hook=controller.pin_hook_conv(PIN_ALPHA))
                else:
                    # pixel mode: baseline frames, then CPU blend to frame0
                    frames = generate_variant_frames(base_img, hook=None)
                    f0 = np.array(frames[0].convert("RGB"), dtype=np.float32)
                    alpha = float(PIN_ALPHA)
                    frames = [
                        Image.fromarray(
                            np.clip((1-alpha)*np.array(fr.convert("RGB"),dtype=np.float32) + alpha*f0, 0, 255
                        ).astype(np.uint8), mode="RGB")
                        for fr in frames
                    ]

            for t, fr in enumerate(frames): fr.save(cdir/f"frames/f{t:03}.png")
            compute_and_save_metrics(frames, AN_DIR/f"{tag}_frame_metrics.csv")
            save_video(frames, cdir/"clip.mp4")

            tracker.dump(tag)
            del frames; gc.collect();
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            print("   ✓ done")

def main():
    imgs = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
    if not imgs: raise FileNotFoundError("No images in WesImages/")
    for fp in imgs: run_one_image(fp)
    tracker.remove()
    print("\n🏁 Finished – videos in", OUT_DIR, "| analyses in", AN_DIR)

if __name__ == "__main__":
    main()
