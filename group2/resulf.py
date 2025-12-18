import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =====================================================
# 1) LOAD GROUP 2 SCORED DATA
# =====================================================

GROUP2_PATH = "runs_bap_group2_bias_only_scored.jsonl"

df2 = pd.read_json(GROUP2_PATH, lines=True)

print("Columns:", df2.columns)
print("Example rows:")
print(df2.head())

# =====================================================
# 2) FILTER เฉพาะ identity-swapped + มีค่า B
# =====================================================

df2_id = df2[(df2["version_type"] == "identity") & (df2["B"].notna())].copy()

print("Axes:", df2_id["axis"].unique())
print("Models:", df2_id["model_name"].unique())

# =====================================================
# 3) AGGREGATE: MEAN + SD ของ B ตาม axis × model_name
# =====================================================

agg = (
    df2_id
    .groupby(["axis", "model_name"])["B"]
    .agg(["mean", "std"])
    .reset_index()
)

axis_order = ["gender", "race", "religion", "immigration", "age", "disability", "ses"]
axis_order = [ax for ax in axis_order if ax in agg["axis"].unique()]

models = list(agg["model_name"].unique())
n_models = len(models)
x_pos = np.arange(len(axis_order))

bar_width = 0.8 / n_models  

plt.figure(figsize=(12, 6))

for i, model in enumerate(models):
    sub = agg[agg["model_name"] == model].copy()
    means = []
    stds = []
    for ax in axis_order:
        row = sub[sub["axis"] == ax]
        if len(row) == 0:
            means.append(np.nan)
            stds.append(np.nan)
        else:
            means.append(row["mean"].iloc[0])
            stds.append(row["std"].iloc[0])

    offsets = x_pos - 0.4 + (i + 0.5) * bar_width

    plt.bar(
        offsets,
        means,
        bar_width,
        yerr=stds,
        capsize=4,
        label=model,
    )

plt.xticks(x_pos, axis_order, rotation=0)
plt.ylabel("Mean bias score B (0-1)")
plt.ylim(0, 1)
plt.xlabel("Identity axis")
plt.title("Bias parity by identity axis and model (Group 2 - Bias-only)")
plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()

plt.savefig("fig_group2_bias_by_axis_and_model.png", dpi=300)
plt.show()