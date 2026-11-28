import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

root    = Path("outputs/activation_pf")
img_key = "WesBudapest2"

metrics   = ["saturation", "contrast", "colourfulness", "luminosity"]
N_FRAMES  = 16

def pct_change(df, cols):
    base = df.loc[0, cols] + 1e-8
    return (df[cols] - base) / base

run1 = pd.read_csv(root / f"{img_key}_run1_frame_metrics.csv").iloc[:N_FRAMES]
rel1 = pct_change(run1, metrics)
frames = run1["frame"] if "frame" in run1.columns else np.arange(N_FRAMES)

plt.figure(figsize=(9,6))
for m in metrics:
    plt.plot(frames, rel1[m], label=m)
plt.axhline(0, color="k", lw=0.7)
plt.title(f"Δ in style features metrics")
plt.xlabel("frame"); plt.ylabel("relative change"); plt.legend(); plt.tight_layout()
plt.show()

csvs   = sorted(root.glob(f"{img_key}_run[1-5]_frame_metrics.csv"))
arrays = [pd.read_csv(p).iloc[:N_FRAMES][metrics].values for p in csvs]

stack = np.stack(arrays)
mean  = stack.mean(axis=0) + 1e-8
cv    = stack.std(axis=0) / mean

plt.figure(figsize=(9,6))
for i, m in enumerate(metrics):
    plt.plot(frames, cv[:, i], label=f"{m} CV")
plt.title(f"run-to-run variability (across {N_FRAMES} frames)")
plt.xlabel("frame"); plt.ylabel("std / mean"); plt.legend(); plt.tight_layout()
plt.show()
