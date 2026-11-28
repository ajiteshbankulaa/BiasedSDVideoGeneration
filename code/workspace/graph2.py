import pandas as pd, matplotlib.pyplot as plt

csv_path = "outputs_biased/aaaa/per_frame_biased.csv"
df = pd.read_csv(csv_path).iloc[:16]

metrics = ["saturation", "contrast", "colourfulness", "luminosity"]
base = df.loc[0, metrics] + 1e-8
rel  = (df[metrics] - base) / base

plt.figure(figsize=(9,6))
for m in metrics:
    plt.plot(df["frame"], rel[m], label=m)
plt.axhline(0, color="k", lw=0.7)
plt.title("Biased run – first 16 frames (percent change vs frame 0)")
plt.xlabel("frame"); plt.ylabel("relative change"); plt.legend(); plt.tight_layout()
plt.show()
