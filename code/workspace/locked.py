"""Alternate between activation freezing and reference blending in generated clips."""

import os, gc, math, cv2, json, warnings, argparse, platform
from pathlib import Path

os.environ.setdefault("XFORMERS_FORCE_DISABLE_TRITON", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64,expandable_segments:True")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from diffusers import StableVideoDiffusionPipeline
from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning)

p = argparse.ArgumentParser()
p.add_argument("--frames", type=int, default=8)
p.add_argument("--steps",  type=int, default=20)
p.add_argument("--fps",    type=int, default=4)
p.add_argument("--size",   type=str, default="768x432", help="WxH")
p.add_argument("--alpha",  type=float, default=0.30)
p.add_argument("--model",  type=str, default="stabilityai/stable-video-diffusion-img2vid-xt")
p.add_argument("--decode-chunk", type=int, default=1, help="Frames per VAE decode chunk (lower = safer)")
p.add_argument("--attn", type=str, default="auto", choices=["auto","sdpa","sliced","xformers"],
               help="Attention backend")
p.add_argument("--pin-mode", type=str, default="pixel", choices=["pixel","conv"],
               help="Where to apply pin blend: CPU pixel-space (safe) or conv_out (risk OOM)")
p.add_argument("--num-clips", type=int, default=10, help="Number of clips to generate (alternating methods)")
args = p.parse_args()

W, H = map(int, args.size.lower().split("x"))
NUM_FRAMES = args.frames
STEPS      = args.steps
FPS        = args.fps
PIN_ALPHA  = args.alpha
MODEL_ID   = args.model
DECODE_CHUNK = max(1, int(args.decode_chunk))
ATTN_MODE  = args.attn
PIN_MODE   = args.pin_mode
NUM_CLIPS  = args.num_clips

METRICS_TO_LOCK = ["luminosity", "saturation", "colourfulness", "contrast"]

if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"   GPU Memory: {gpu_memory:.1f}GB")

    if gpu_memory < 5.0:
        print("   Detected limited VRAM - applying 4GB optimizations")
        if NUM_FRAMES > 12:
            NUM_FRAMES = 12
            print(f"   Clamped frames to {NUM_FRAMES} for 4GB VRAM")
        if W * H > 768 * 432:
            W, H = 768, 432
            print(f"   Clamped resolution to {W}x{H} for 4GB VRAM")

ROOT_RAW   = Path("outputs/activation_pf")
STILLS_DIR = Path("WesImages")
OUT_FZ = Path("outputs_freeze"); OUT_FZ.mkdir(exist_ok=True)
OUT_PIN = Path("outputs_pin");   OUT_PIN.mkdir(exist_ok=True)

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE     = torch.float16 if DEVICE == "cuda" else torch.float32

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()

fm_csv = next(ROOT_RAW.glob("*_frame_metrics.csv"), None)
if fm_csv is None:
    raise FileNotFoundError("No *_frame_metrics.csv in outputs/activation_pf/")
TAG = fm_csv.stem.replace("_frame_metrics", "")
print(f"▶ baseline  {TAG}   (device={DEVICE})")

clip_prefix = TAG.split("_run")[0]
still_path  = next(STILLS_DIR.glob(f"{clip_prefix}*"), None)
if still_path is None:
    raise FileNotFoundError(f"No still beginning with {clip_prefix} in WesImages/")

seed = 12345
meta_path = Path("outputs/svd_xt_pf/meta.json")
if meta_path.exists():
    try:
        run_no = int(TAG.split("_run")[-1])
        meta   = json.loads(meta_path.read_text())
        seed   = next(e["seed"] for e in meta
                      if e["still"].startswith(clip_prefix) and e["run"] == run_no)
    except Exception:
        pass
print(f"   still = {still_path.name}   seed = {seed}")

def aggressive_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

print("Loading pipeline components...")
pipe = StableVideoDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    variant="fp16" if DTYPE==torch.float16 else None,
    use_safetensors=True
)

if DEVICE == "cuda":
    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if gpu_memory_gb < 3.5:
        pipe.enable_sequential_cpu_offload()
        print("   Using sequential CPU offload (ultra-conservative)")
    else:
        try:
            pipe.enable_model_cpu_offload()
            print("   Using model CPU offload (balanced)")
        except Exception:
            pipe.to(DEVICE)
            print("   Loaded to GPU directly")
else:
    pipe.to(DEVICE)

def _configure_attention(pipe, mode: str):
    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0

    if mode == "auto":
        if gpu_memory_gb < 3.5:
            mode = "sliced"
        elif platform.system().lower().startswith("win"):
            mode = "sdpa"
        else:
            try:
                from diffusers.utils.import_utils import is_xformers_available
                mode = "xformers" if is_xformers_available() else "sdpa"
            except Exception:
                mode = "sdpa"

    if mode == "xformers":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("   attention: xformers"); return
        except Exception as e:
            print(f"   xformers failed ({e}); falling back to SDPA.")
            mode = "sdpa"

    if mode == "sdpa":
        try:
            from diffusers.models.attention_processor import AttnProcessor2_0
            pipe.unet.set_attn_processor(AttnProcessor2_0())
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "set_attn_processor"):
                pipe.vae.set_attn_processor(AttnProcessor2_0())
            print("   attention: SDPA (Torch 2.x)"); return
        except Exception as e:
            print(f"   SDPA not available ({e}); using sliced.")
            mode = "sliced"

    if gpu_memory_gb < 3.5:
        slice_size = 1
    elif gpu_memory_gb < 5.0:
        slice_size = 2
    else:
        slice_size = "auto"

    pipe.enable_attention_slicing(slice_size)
    print(f"   attention: sliced (size={slice_size})")

if hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()
if hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()

_configure_attention(pipe, ATTN_MODE)

aggressive_cleanup()

frozen_act_cpu = None

@torch.no_grad()
def _capture_hook(_m, _i, out):
    global frozen_act_cpu
    if frozen_act_cpu is None:
        f0 = out[:, :, 0] if out.ndim == 5 else out
        frozen_act_cpu = f0.detach().to("cpu", torch.float16).contiguous()

probe_size = min(W//4, H//4, 256)
probe_still = Image.open(still_path).convert("RGB").resize((probe_size, probe_size), Image.LANCZOS)
h_tmp = pipe.unet.conv_out.register_forward_hook(_capture_hook)

print("   Probing with minimal settings...")
with torch.inference_mode():
    try:
        _ = pipe(
            image=probe_still,
            num_frames=2,
            num_inference_steps=1,
            generator=torch.Generator(device="cpu").manual_seed(seed),
            output_type="pil",
            fps=FPS,
            decode_chunk_size=1,
        )
    except Exception as e:
        print(f"Probe failed: {e}")
        raise

h_tmp.remove()
del probe_still
aggressive_cleanup()

if frozen_act_cpu is None:
    raise RuntimeError("Failed to capture conv_out activation for frame 0.")
print(f"   frozen conv_out shape (probe, CPU): {tuple(frozen_act_cpu.shape)}")

_rep_cache_cpu = {}

@torch.no_grad()
def _cpu_resized_pinned(tpl_cpu, out):
    key = (tuple(out.shape), str(out.dtype))
    if key in _rep_cache_cpu:
        return _rep_cache_cpu[key]
    tpl = tpl_cpu
    if tpl.shape[0] != out.shape[0]:
        rep_b = math.ceil(out.shape[0] / tpl.shape[0])
        tpl = tpl.repeat(rep_b, 1, 1, 1)[:out.shape[0]]
    # interpolate on CPU in fp32, then cast to fp16 for copy
    if tpl.shape[-2:] != out.shape[-2:]:
        tpl32 = tpl.to(dtype=torch.float32, device="cpu")
        tpl32 = torch.nn.functional.interpolate(
            tpl32, size=out.shape[-2:], mode="bilinear", align_corners=False
        )
        tpl = tpl32.to(dtype=torch.float16)
    tpl = tpl.contiguous()
    try:
        tpl = tpl.pin_memory()
    except Exception:
        pass
    _rep_cache_cpu[key] = tpl
    return tpl

def freeze_hook(tpl_cpu):
    @torch.no_grad()
    def _h(_m, _i, out):
        try:
            rep_cpu = _cpu_resized_pinned(tpl_cpu, out)
            out.copy_(rep_cpu, non_blocking=False)
            return out
        except Exception as e:
            print(f"Hook error: {e}")
            return out
    return _h

def pin_hook_conv(tpl_cpu, alpha):
    @torch.no_grad()
    def _h(_m, _i, out):
        try:
            rep_cpu = _cpu_resized_pinned(tpl_cpu, out)
            out.mul_(1 - alpha)
            out.add_(rep_cpu, alpha=alpha)
            return out
        except Exception as e:
            print(f"Pin hook error: {e}")
            return out
    return _h

def calculate_metrics(pil_img):
    """Calculate multiple image metrics: luminosity, saturation, colourfulness, contrast"""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0

    y = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2HLS)[..., 1]
    luminosity = float(y.mean() / 255.0)

    hsv = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    saturation = float(hsv[..., 1].mean() / 255.0)

    lab = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    a, b = lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128
    sigma_a, sigma_b = np.std(a), np.std(b)
    mu_a, mu_b = np.mean(a), np.mean(b)
    colourfulness = np.sqrt(sigma_a**2 + sigma_b**2) + 0.3 * np.sqrt(mu_a**2 + mu_b**2)
    colourfulness = float(colourfulness / 100.0)

    gray = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    contrast = float(np.std(gray))

    return {
        "luminosity": luminosity,
        "saturation": saturation,
        "colourfulness": colourfulness,
        "contrast": contrast
    }

def save_video_and_metrics(frames, out_dir: Path, label: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    mp4 = cv2.VideoWriter(str(out_dir / "clip.mp4"), fourcc, FPS, (W, H))

    for i, fr in enumerate(frames):
        metrics = calculate_metrics(fr)
        metrics["frame"] = i
        all_metrics.append(metrics)

        rgb = np.array(fr.convert("RGB"))
        mp4.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    mp4.release()

    df = pd.DataFrame(all_metrics)
    df.to_csv(out_dir / "frame_metrics.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, metric in enumerate(METRICS_TO_LOCK):
        axes[i].plot(df["frame"], df[metric], marker="o", linewidth=2, markersize=4)
        axes[i].set_title(f"{metric.capitalize()} – {label}")
        axes[i].set_xlabel("Frame")
        axes[i].set_ylabel(metric.capitalize())
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "metrics_drift.png", dpi=150, bbox_inches='tight')
    plt.close()

    for metric in METRICS_TO_LOCK:
        plt.figure(figsize=(6, 3))
        plt.plot(df[metric], marker="o", linewidth=2)
        plt.title(f"{metric.capitalize()} – {label}")
        plt.xlabel("Frame")
        plt.ylabel(metric.capitalize())
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"{metric}_drift.png", dpi=150)
        plt.close()

def run_pipeline_with_optional_hook(hook=None):
    handle = None
    if hook is not None:
        handle = pipe.unet.conv_out.register_forward_hook(hook)

    still = Image.open(still_path).convert("RGB").resize((W, H), Image.LANCZOS)

    try:
        aggressive_cleanup()

        with torch.inference_mode():
            if torch.cuda.is_available():
                initial_memory = torch.cuda.memory_allocated() / (1024**2)
                print(f"   Initial GPU memory: {initial_memory:.1f}MB")

            out = pipe(
                image=still,
                num_frames=NUM_FRAMES,
                num_inference_steps=STEPS,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                output_type="pil",
                fps=FPS,
                decode_chunk_size=DECODE_CHUNK,
            )
            frames = out.frames[0]

    except torch.cuda.OutOfMemoryError as e:
        print(f"CUDA OOM during generation: {e}")
        print("Try reducing --frames, --steps, or --size further")
        raise
    except RuntimeError as e:
        if "CUBLAS_STATUS_INTERNAL_ERROR" in str(e):
            print(f"CUBLAS error (likely memory fragmentation): {e}")
            print("Cleaning up and retrying with more conservative settings...")
            aggressive_cleanup()
            if NUM_FRAMES > 4:
                print("   Reducing frame count for retry...")
                with torch.inference_mode():
                    out = pipe(
                        image=still,
                        num_frames=max(4, NUM_FRAMES // 2),
                        num_inference_steps=max(10, STEPS // 2),
                        generator=torch.Generator(device="cpu").manual_seed(seed),
                        output_type="pil",
                        fps=FPS,
                        decode_chunk_size=1,
                    )
                    frames = out.frames[0]
            else:
                raise
        else:
            raise
    finally:
        if handle is not None:
            handle.remove()
        del still
        aggressive_cleanup()

    return frames

def gen_freeze(clip_num):
    print(f"   Running freeze (clip {clip_num + 1}) …")
    try:
        current_seed = seed + clip_num
        global pipe

        frames = run_pipeline_with_optional_hook_seeded(freeze_hook(frozen_act_cpu), current_seed)
        tag_with_num = f"{TAG}_clip{clip_num + 1:02d}"
        out_dir = OUT_FZ / tag_with_num
        save_video_and_metrics(frames, out_dir, f"freeze (clip {clip_num + 1})")
        del frames
        aggressive_cleanup()

        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_reserved() / (1024**2)
            print(f"   ✔ freeze clip {clip_num + 1} saved → {out_dir}   (peak VRAM ~ {peak:.0f} MB)")
        else:
            print(f"   ✔ freeze clip {clip_num + 1} saved → {out_dir}")
    except Exception as e:
        print(f"   ✗ freeze clip {clip_num + 1} failed: {e}")
        raise

def gen_pin(clip_num):
    print(f"   Running pin (mode={PIN_MODE}, clip {clip_num + 1}) …")
    try:
        current_seed = seed + clip_num

        if PIN_MODE == "conv":
            if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5 * (1024**3):
                print("   Forcing pixel mode for 4GB VRAM safety")
                PIN_MODE_ACTUAL = "pixel"
            else:
                PIN_MODE_ACTUAL = "conv"
        else:
            PIN_MODE_ACTUAL = PIN_MODE

        if PIN_MODE_ACTUAL == "conv":
            frames = run_pipeline_with_optional_hook_seeded(pin_hook_conv(frozen_act_cpu, PIN_ALPHA), current_seed)
            tag_with_num = f"{TAG}_clip{clip_num + 1:02d}"
            out_dir = OUT_PIN / tag_with_num
            save_video_and_metrics(frames, out_dir, f"pin α={PIN_ALPHA} (conv, clip {clip_num + 1})")
            del frames
            aggressive_cleanup()

            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_reserved() / (1024**2)
                print(f"   ✔ pin(conv) clip {clip_num + 1} saved → {out_dir}   (peak VRAM ~ {peak:.0f} MB)")
            else:
                print(f"   ✔ pin(conv) clip {clip_num + 1} saved → {out_dir}")
            return

        frames = run_pipeline_with_optional_hook_seeded(None, current_seed)
        frame0 = np.asarray(frames[0].convert("RGB"), dtype=np.float32)
        alpha = float(PIN_ALPHA)
        blended = []

        for fr in frames:
            arr = np.asarray(fr.convert("RGB"), dtype=np.float32)
            out = (1.0 - alpha) * arr + alpha * frame0
            out = np.clip(out, 0, 255).astype(np.uint8)
            blended.append(Image.fromarray(out, mode="RGB"))

        tag_with_num = f"{TAG}_clip{clip_num + 1:02d}"
        out_dir = OUT_PIN / tag_with_num
        save_video_and_metrics(blended, out_dir, f"pin α={PIN_ALPHA} (pixel, clip {clip_num + 1})")
        del frames, blended
        aggressive_cleanup()

        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_reserved() / (1024**2)
            print(f"   ✔ pin(pixel) clip {clip_num + 1} saved → {out_dir}   (peak VRAM ~ {peak:.0f} MB)")
        else:
            print(f"   ✔ pin(pixel) clip {clip_num + 1} saved → {out_dir}")
    except Exception as e:
        print(f"   ✗ pin clip {clip_num + 1} failed: {e}")
        raise

def run_pipeline_with_optional_hook_seeded(hook=None, seed_val=12345):
    handle = None
    if hook is not None:
        handle = pipe.unet.conv_out.register_forward_hook(hook)

    still = Image.open(still_path).convert("RGB").resize((W, H), Image.LANCZOS)

    try:
        aggressive_cleanup()

        with torch.inference_mode():
            if torch.cuda.is_available():
                initial_memory = torch.cuda.memory_allocated() / (1024**2)
                print(f"   Initial GPU memory: {initial_memory:.1f}MB")

            out = pipe(
                image=still,
                num_frames=NUM_FRAMES,
                num_inference_steps=STEPS,
                generator=torch.Generator(device="cpu").manual_seed(seed_val),
                output_type="pil",
                fps=FPS,
                decode_chunk_size=DECODE_CHUNK,
            )
            frames = out.frames[0]

    except torch.cuda.OutOfMemoryError as e:
        print(f"CUDA OOM during generation: {e}")
        print("Try reducing --frames, --steps, or --size further")
        raise
    except RuntimeError as e:
        if "CUBLAS_STATUS_INTERNAL_ERROR" in str(e):
            print(f"CUBLAS error (likely memory fragmentation): {e}")
            print("Cleaning up and retrying with more conservative settings...")
            aggressive_cleanup()
            if NUM_FRAMES > 4:
                print("   Reducing frame count for retry...")
                with torch.inference_mode():
                    out = pipe(
                        image=still,
                        num_frames=max(4, NUM_FRAMES // 2),
                        num_inference_steps=max(10, STEPS // 2),
                        generator=torch.Generator(device="cpu").manual_seed(seed_val),
                        output_type="pil",
                        fps=FPS,
                        decode_chunk_size=1,
                    )
                    frames = out.frames[0]
            else:
                raise
        else:
            raise
    finally:
        if handle is not None:
            handle.remove()
        del still
        aggressive_cleanup()

    return frames

def run_alternating_generation():
    print(f"\n🚀 Generating {NUM_CLIPS} clips, alternating between freeze and pin methods...")

    success_count = 0
    for i in range(NUM_CLIPS):
        try:
            if i % 2 == 0:
                print(f"\n--- Clip {i + 1}/{NUM_CLIPS} (FREEZE METHOD) ---")
                gen_freeze(i)
            else:
                print(f"\n--- Clip {i + 1}/{NUM_CLIPS} (PIN METHOD) ---")
                gen_pin(i)

            success_count += 1

        except Exception as e:
            print(f"❌ Failed to generate clip {i + 1}: {e}")
            print("Continuing with next clip...")
            continue

    print(f"\n🏁 Generation complete! Successfully created {success_count}/{NUM_CLIPS} clips")
    print(f"   Freeze clips: outputs_freeze/")
    print(f"   Pin clips: outputs_pin/")

    return success_count

try:
    success_count = run_alternating_generation()

    if success_count == 0:
        print("\n❌ No clips were successfully generated.")
        print("Try reducing parameters: --frames, --steps, --size, or increasing --decode-chunk")
    elif success_count < NUM_CLIPS:
        print(f"\n⚠️  Only {success_count}/{NUM_CLIPS} clips generated successfully.")
        print("Some clips failed - check the error messages above.")
    else:
        print(f"\n✅ All {NUM_CLIPS} clips generated successfully!")
        print(f"    Metrics tracked: {', '.join(METRICS_TO_LOCK)}")

except torch.cuda.OutOfMemoryError:
    print("\n❌ CUDA OOM – Your GPU VRAM is insufficient with current settings.")
    print("Try these options:")
    print("  python otherAproaches.py --frames 6 --steps 15 --size 512x288 --decode-chunk 1 --num-clips 5")
    print("  or")
    print("  python otherAproaches.py --frames 4 --steps 10 --size 448x256 --decode-chunk 1 --num-clips 3")
except Exception as e:
    print(f"\n❌ Unexpected error: {e}")
    print("Check your CUDA installation and GPU drivers.")
    print("If the error persists, try reducing --num-clips or other parameters.")
