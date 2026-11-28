import json, csv, shutil, gc, cv2, torch, math, numpy as np, random
from diffusers import StableVideoDiffusionPipeline
from PIL import Image
from pathlib import Path
from scipy.stats import entropy
import matplotlib.pyplot as plt

torch.manual_seed(0)
DEVICE, DTYPE = "cuda", torch.float16

MODEL_ID = "stabilityai/stable-video-diffusion-img2vid-xt"
IMG_DIR  = Path("WesImages")
OUT_DIR  = Path("outputs/svd_xt_pf");      OUT_DIR.mkdir(parents=True, exist_ok=True)
AN_DIR   = Path("outputs/activation_pf");  AN_DIR.mkdir(parents=True, exist_ok=True)

NUM_FRAMES, FPS      = 16, 4
H, W                 = 576, 1024
STEPS, NOISE_AUG     = 25, 0.0
DECODE_CH            = 1
TARGET_DURATION      = 6
OVERLAP_FRAMES       = 4
TOP_CHANNELS         = 500
RUNS_PER_IMAGE       = 5


class FixedActivationTracker:
    """
    One activation snapshot per layer per clip.
    For every 5-D or 4-D tensor it writes `per_frame_means` (C × T) so you can
    correlate channel activity with style metrics frame-by-frame.
    """
    def __init__(self):
        self.activations, self.hooks, self.logged = {}, [], set()

    def hook_fn(self, lname):
        def _hook(_m, _i, out):
            if lname in self.logged or not torch.is_tensor(out):
                return
            with torch.no_grad():
                rec = {"shape": list(out.shape),
                       "mean" : float(out.mean()),
                       "std"  : float(out.std()),
                       "max"  : float(out.max()),
                       "min"  : float(out.min())}

                if out.ndim >= 3:
                    ch = (out.mean(dim=[0, 3, 4]) if out.ndim == 5
                          else out.mean(dim=[0, 2, 3])).cpu()
                    k  = min(TOP_CHANNELS, ch.numel())
                    idx = torch.topk(ch.abs(), k).indices
                    rec["top_channels"], rec["top_values"] = idx.tolist(), ch[idx].tolist()

                    # 5-D video tensor: [B, C, T, H, W]  → C × T
                    if out.ndim == 5:
                        pf = out.mean(dim=[3, 4]).squeeze(0).cpu()
                        rec["per_frame_means"] = pf.tolist()

                    # 4-D video tensor: [B, C, H, W]     → C × B (B=frames)
                    elif out.ndim == 4 and out.shape[0] > 1:
                        pf = out.mean(dim=[2, 3]).cpu().T
                        rec["per_frame_means"] = pf.tolist()

                self.activations[lname] = [rec]
                self.logged.add(lname)
        return _hook

    def register(self, pipe):
        wanted = [
            "mid_block.resnets.0.conv1", "mid_block.resnets.1.conv2",
            "up_blocks.1.resnets.1.conv2", "up_blocks.2.resnets.1.conv2",
            "up_blocks.3.resnets.1.conv2", "conv_out",
            "decoder.conv_in", "decoder.mid_block.resnets.0.conv1"
        ]
        for n, m in pipe.unet.named_modules():
            if any(w in n for w in wanted):
                self.hooks.append(m.register_forward_hook(self.hook_fn(f"unet.{n}")))
        for n, m in pipe.vae.named_modules():
            if n in wanted:
                self.hooks.append(m.register_forward_hook(self.hook_fn(f"vae.{n}")))
        print(f"Hooks registered: {len(self.hooks)}")

    def reset(self):
        self.activations.clear(); self.logged.clear()

    def dump(self, tag):
        (AN_DIR/f"{tag}_analysis.json").write_text(json.dumps(self.activations, indent=2))

        for lname, rec in self.activations.items():
            rec = rec[0]
            if "per_frame_means" not in rec:
                continue
            pf = rec["per_frame_means"]
            C, T = len(pf), len(pf[0])
            rows = [{"frame": t, **{f"ch{c}": pf[c][t] for c in range(C)}} for t in range(T)]
            clean = lname.replace(".", "_").replace("/", "_")
            with open(AN_DIR/f"{tag}_{clean}_channels.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        return list(self.activations.keys())

    def remove(self):
        for h in self.hooks: h.remove()
        self.hooks.clear()


def hue_entropy(h):
    hist, _ = np.histogram(h, bins=36, range=(0, 180))
    return float(entropy(hist + 1e-6, base=2) / math.log2(36))

def colourfulness(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb  = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))

def warmth_ratio(h):
    warm = np.count_nonzero((h >= 15) & (h <= 35))
    teal = np.count_nonzero((h >= 90) & (h <= 110))
    return float(warm) / (teal + 1e-6)


pipe = StableVideoDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
pipe.enable_attention_slicing(); pipe.enable_sequential_cpu_offload()

def svd_frames(o): return o["frames"] if isinstance(o, dict) else o.frames


def generate_video(img, seed, tracker):
    frames_all, clips = [], math.ceil(TARGET_DURATION / (NUM_FRAMES / FPS))
    for c in range(clips):
        torch.manual_seed(seed + c); torch.cuda.empty_cache(); tracker.reset()
        with torch.autocast(DEVICE, dtype=DTYPE):
            out = pipe(image=img, num_frames=NUM_FRAMES, num_inference_steps=STEPS,
                       noise_aug_strength=NOISE_AUG, decode_chunk_size=DECODE_CH,
                       generator=torch.Generator(device=DEVICE).manual_seed(seed + c),
                       output_type="pt", motion_bucket_id=30 + 10*c, fps=FPS)
        vid = svd_frames(out).squeeze(0)
        frames_all.extend(vid if c == 0 else vid[OVERLAP_FRAMES:])
        img = Image.fromarray((vid[-1].clamp(0,1).cpu().numpy()*255).astype("uint8").transpose(1,2,0))
        del out, vid; gc.collect()
    return torch.stack(frames_all)


tracker = FixedActivationTracker(); tracker.register(pipe)
fourcc = cv2.VideoWriter_fourcc(*"mp4v"); meta = []

imgs = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
if not imgs: raise FileNotFoundError("No images in WesImages/")

for fp in imgs:
    for run in range(RUNS_PER_IMAGE):
        seed = random.randint(0, 2**31-1); torch.manual_seed(seed)

        im = Image.open(fp).convert("RGB")
        ar, tr = im.width/im.height, W/H
        nw, nh = (W, int(W/ar)) if ar>tr else (int(H*ar), H)
        im = im.resize((nw, nh), Image.LANCZOS)
        l, t = (nw-W)//2, (nh-H)//2
        im = im.crop((l, t, l+W, t+H))

        tag  = f"{fp.stem}_run{run+1}"
        cdir = OUT_DIR/tag; shutil.rmtree(cdir, True); (cdir/"frames").mkdir(parents=True, exist_ok=True)
        im.save(cdir/"keyframe.png")

        print(f"\n🖼  {tag}")
        vid = generate_video(im, seed, tracker)
        layers = tracker.dump(tag)

        feats, writer = [], cv2.VideoWriter(str(cdir/"clip.mp4"), fourcc, FPS, (W, H))
        for t, fr in enumerate(vid):
            rgb  = (fr.clamp(0,1).cpu().numpy()*255).astype("uint8").transpose(1,2,0)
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

            Image.fromarray(rgb).save(cdir/f"frames/f{t:03}.png")
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()

        with open(AN_DIR/f"{tag}_frame_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, feats[0].keys()); writer.writeheader(); writer.writerows(feats)

        meta.append({"still": fp.name, "run": run+1, "seed": seed,
                     "frames": len(vid), "duration": len(vid)/FPS,
                     "layers": layers})
        del vid; gc.collect(); torch.cuda.empty_cache(); print("   ✓ done")

(OUT_DIR/"meta.json").write_text(json.dumps(meta, indent=2))
tracker.remove(); print("\n🏁 Finished – videos in", OUT_DIR, "| analyses in", AN_DIR)
