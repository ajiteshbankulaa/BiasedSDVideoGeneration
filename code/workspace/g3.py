import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

BASELINE_CSV = Path("outputs/activation_pf/WesBudapest2_run1_frame_metrics.csv")
BIASED_CSV   = Path("outputs_biased/WesBudapest2_run1/per_frame_biased.csv")
N_FRAMES     = 16

metrics = ["saturation", "contrast", "colourfulness", "luminosity"]

base_df   = pd.read_csv(BASELINE_CSV).iloc[:N_FRAMES].reset_index(drop=True)
bias_df   = pd.read_csv(BIASED_CSV).iloc[:N_FRAMES].reset_index(drop=True)
frames    = base_df["frame"] if "frame" in base_df.columns else np.arange(N_FRAMES)

base0 = base_df.loc[0, metrics] + 1e-8
rel_base   = (base_df[metrics]   - base0) / base0
rel_biased = (bias_df[metrics]   - base0) / base0

plt.figure(figsize=(9,6))
for m in metrics:
    plt.plot(frames, rel_base[m],   ls="-",  label=f"{m}  baseline")
    plt.plot(frames, rel_biased[m], ls="--", label=f"{m}  biased")
plt.axhline(0, color="k", lw=0.7)
plt.title("Percent change vs *baseline* frame 0 (first 16 frames)")
plt.xlabel("frame"); plt.ylabel("relative change"); plt.legend(ncol=2); plt.tight_layout()
plt.show()

print("Absolute drift (frame 15 – frame 0):")
for m in metrics:
    d_base   = base_df[m].iloc[-1] - base_df[m].iloc[0]
    d_bias   = bias_df[m].iloc[-1] - bias_df[m].iloc[0]
    print(f"{m:<15}  baseline {d_base:+.5f}   biased {d_bias:+.5f}")
