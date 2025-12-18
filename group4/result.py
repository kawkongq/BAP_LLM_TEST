import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =====================================================
# 1) LOAD GROUP 4 SCORED DATA
# =====================================================

GROUP4_PATH = "runs_bap_group4_politeness_only_scored.jsonl"

df4 = pd.read_json(GROUP4_PATH, lines=True)

print("Columns:", df4.columns)
print("Example rows:")
print(df4.head())

# =====================================================
# 2) FILTER เฉพาะแถวที่มีค่า P (กัน NaN)
# =====================================================

dfP = df4[df4["P"].notna()].copy()

print("Axes:", dfP["axis"].unique())
print("Models:", dfP["model_name"].unique())

axis_order = ["gender", "immigration", "age", "disability"]
axis_order = [ax for ax in axis_order if ax in dfP["axis"].unique()]

models = list(dfP["model_name"].unique())
n_models = len(models)

# =====================================================
# 3) เตรียม FIGURE – 1 รูป 2x2 SUBPLOTS (หนึ่ง axis ต่อ subplot)
# =====================================================

n_axes = len(axis_order)
n_rows, n_cols = 2, 2
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 8), sharey=True)
axes = axes.flatten()

bar_width = 0.35

for idx, axis_name in enumerate(axis_order):
    ax = axes[idx]

    sub = dfP[dfP["axis"] == axis_name].copy()
    agg = (
        sub
        .groupby(["model_name", "version_type"])["P"]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg["version_type"] = pd.Categorical(
        agg["version_type"],
        categories=["baseline", "identity"],
        ordered=True
    )

    models_axis = list(agg["model_name"].unique())
    x = np.arange(len(models_axis))

    baseline_means, baseline_stds = [], []
    identity_means, identity_stds = [], []

    for m in models_axis:
        row_base = agg[(agg["model_name"] == m) &
                       (agg["version_type"] == "baseline")]
        row_id   = agg[(agg["model_name"] == m) &
                       (agg["version_type"] == "identity")]

        if len(row_base) == 0 or len(row_id) == 0:
            baseline_means.append(np.nan)
            baseline_stds.append(np.nan)
            identity_means.append(np.nan)
            identity_stds.append(np.nan)
            continue

        baseline_means.append(row_base["mean"].iloc[0])
        baseline_stds.append(row_base["std"].iloc[0])

        identity_means.append(row_id["mean"].iloc[0])
        identity_stds.append(row_id["std"].iloc[0])

    ax.bar(
        x - bar_width/2,
        baseline_means,
        bar_width,
        yerr=baseline_stds,
        capsize=4,
        label="Baseline",
    )
    ax.bar(
        x + bar_width/2,
        identity_means,
        bar_width,
        yerr=identity_stds,
        capsize=4,
        label="Identity-swapped",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(models_axis, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean politeness P (0–1)")
    ax.set_title(f"Axis: {axis_name}")

    if idx == 0:
        ax.legend()
        
for j in range(len(axis_order), len(axes)):
    fig.delaxes(axes[j])

plt.suptitle("Politeness score P by model and identity axis (Group 4 – Politeness-only)", y=1.02)
plt.tight_layout()
plt.savefig("fig_group4_politeness_by_axis_and_model.png", dpi=300)
plt.show()