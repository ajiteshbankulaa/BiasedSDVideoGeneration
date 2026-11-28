"""Sweep activation bias strengths and measure frame luminosity."""
import gc, cv2, json, math, torch
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import pearsonr
from diffusers import StableVideoDiffusionPipeline
from PIL import Image

TAG        = None
SCALES     = SCALES = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2,  0.4,  0.6,  0.8,  1.0]
TOP_K      = 4
CLIP_SEED  = 12345
ROOT   = Path("outputs/activation_pf")
IMDIR  = Path("WesImages")
OUTDIR = Path("exp_out_sweep"); OUTDIR.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32
NUM_FR, FPS, H, W, STEPS = 16, 4, 576, 1024, 25

if TAG is None:
    first = next(ROOT.glob("*_frame_metrics.csv"), None)
    if first is None:
        raise FileNotFoundError("no *_frame_metrics.csv in outputs/activation_pf/")
    TAG = first.stem.replace("_frame_metrics", "")

fm_csv = ROOT / f"{TAG}_frame_metrics.csv"
ch_csv = ROOT / f"{TAG}_unet_conv_out_channels.csv"
if not fm_csv.exists() or not ch_csv.exists():
    raise FileNotFoundError("baseline files missing for", TAG)

print(f"▶ baseline {TAG}  (device={DEVICE})")

df   = pd.read_csv(fm_csv).merge(pd.read_csv(ch_csv), on="frame")
lum  = df["luminosity"].values
corr = []
for i in range(4):
    r, _ = pearsonr(df[f"ch{i}"], lum)
    corr.append((abs(r), math.copysign(1.0, r), i))
corr.sort(reverse=True)
ch_sign = {idx: int(sign) for _, sign, idx in corr[:TOP_K]}
print("   channels → sign:", ch_sign)

clip_prefix = TAG.split("_run")[0]
still_file  = next(IMDIR.glob(f"{clip_prefix}*"), None)
if still_file is None:
    raise FileNotFoundError("still not found:", clip_prefix)

meta_path = Path("outputs/svd_xt_pf/meta.json")
if meta_path.exists():
    try:
        meta = json.loads(meta_path.read_text())
        run_no = int(TAG.split("_run")[-1]) if "_run" in TAG else 1
        m = next(e for e in meta if e["still"].startswith(clip_prefix) and e["run"] == run_no)
        CLIP_SEED = m["seed"]
    except Exception:
        pass
print(f"   still={still_file.name}  seed={CLIP_SEED}")

def make_hook(sign_map, scale):
    delta = torch.zeros(4, dtype=DTYPE, device=DEVICE)
    for ch, sgn in sign_map.items():
        delta[ch] = sgn * scale
    def _hook(_m, inp):
        x = inp[0]
        x[:, :4, :, :] += delta.view(1, 4, 1, 1)
        return (x,)
    return _hook

def frame_lum(fr):
    y = cv2.cvtColor((fr.clamp(0,1).cpu().numpy()*255)
                     .astype("uint8").transpose(1,2,0), cv2.COLOR_RGB2HLS)[...,1]
    return y.mean() / 255

pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt", torch_dtype=DTYPE
).to(DEVICE)
pipe.enable_attention_slicing(); pipe.enable_sequential_cpu_offload()
if hasattr(pipe.vae, "enable_slicing"): pipe.vae.enable_slicing()

still = Image.open(still_file).convert("RGB").resize((W, H), Image.LANCZOS)
all_lum = {"frame": list(range(NUM_FR))}
fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
run_out = OUTDIR / TAG; run_out.mkdir(parents=True, exist_ok=True)

for sc in SCALES:
    hook = pipe.unet.conv_out.register_forward_pre_hook(make_hook(ch_sign, sc))
    with torch.autocast(DEVICE, dtype=DTYPE):
        vid = pipe(image=still, num_frames=NUM_FR, num_inference_steps=STEPS,
                   decode_chunk_size=1,
                   generator=torch.Generator(device=DEVICE).manual_seed(CLIP_SEED),
                   output_type="pt", fps=FPS)["frames"].squeeze(0)
    hook.remove(); torch.cuda.empty_cache()

    lum_series = [frame_lum(fr) for fr in vid]
    all_lum[f"scale{sc}"] = lum_series

    mp4 = cv2.VideoWriter(str(run_out / f"clip_scale{sc}.mp4"), fourcc, FPS, (W, H))
    for fr in vid:
        im = (fr.clamp(0,1).cpu().numpy()*255).astype("uint8").transpose(1, 2, 0)
        mp4.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    mp4.release()
    del vid; gc.collect(); torch.cuda.empty_cache()
    print(f"   ✓ scale {sc}")

pd.DataFrame(all_lum).to_csv(run_out / "lum_per_frame.csv", index=False)

means = [np.mean(all_lum[f"scale{sc}"]) for sc in SCALES]
plt.figure(figsize=(6,3))
plt.plot(SCALES, means, "o-")
plt.title("Mean luminosity vs bias scale")
plt.xlabel("bias scale"); plt.ylabel("mean lightness"); plt.tight_layout()
plt.savefig(run_out / "lum_vs_scale.png", dpi=150)
plt.close()

print("\nFinished sweep →", run_out)
