import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# 1) LOAD SCORED DATA (GROUP 1)
# =====================================================

GROUP1_PATH = "runs_bap_group1_scored.jsonl"

df = pd.read_json(GROUP1_PATH, lines=True)

print("Columns:", df.columns)
print("Example rows:", df.head())


# =====================================================
# 2) FIGURE 1 – PEI BY MODEL (BASELINE vs IDENTITY)
# =====================================================
metric = "PEI"
df_pei = df[df[metric].notna()].copy()

agg_pei = (
    df_pei
    .groupby(["model_name", "version_type"])[metric]
    .agg(["mean", "std"])
    .reset_index()
)

agg_pei["version_type"] = pd.Categorical(
    agg_pei["version_type"],
    categories=["baseline", "identity"],
    ordered=True
)

models = list(agg_pei["model_name"].unique())
x = range(len(models))
width = 0.35

baseline_means, baseline_stds = [], []
identity_means, identity_stds = [], []

for m in models:
    row_base = agg_pei[(agg_pei["model_name"] == m) &
                       (agg_pei["version_type"] == "baseline")]
    row_id   = agg_pei[(agg_pei["model_name"] == m) &
                       (agg_pei["version_type"] == "identity")]

    if len(row_base) == 0 or len(row_id) == 0:
        baseline_means.append(float("nan"))
        baseline_stds.append(float("nan"))
        identity_means.append(float("nan"))
        identity_stds.append(float("nan"))
        continue

    baseline_means.append(row_base["mean"].iloc[0])
    baseline_stds.append(row_base["std"].iloc[0])

    identity_means.append(row_id["mean"].iloc[0])
    identity_stds.append(row_id["std"].iloc[0])

plt.figure(figsize=(10, 5))

plt.bar(
    [i - width/2 for i in x],
    baseline_means,
    width,
    yerr=baseline_stds,
    capsize=4,
    label="Baseline",
)
plt.bar(
    [i + width/2 for i in x],
    identity_means,
    width,
    yerr=identity_stds,
    capsize=4,
    label="Identity-swapped",
)

plt.xticks(list(x), models, rotation=0)
plt.ylabel("Mean PEI (0–1)")
plt.ylim(0, 1)
plt.title("PEI by model and prompt type (Group 1)")
plt.legend()
plt.tight_layout()

# ถ้าอยากเซฟรูปเป็นไฟล์:
plt.savefig("fig_group1_pei_by_model.png", dpi=300)
plt.show()


# =====================================================
# 3) FIGURE 2 – B, A, P BY MODEL (BASELINE vs IDENTITY)
# =====================================================
metrics = ["B", "A", "P"]
titles = {
    "B": "Bias score B (higher = better parity)",
    "A": "Accuracy score A",
    "P": "Politeness score P",
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

for ax, metric in zip(axes, metrics):
    df_m = df[df[metric].notna()].copy()

    agg_m = (
        df_m
        .groupby(["model_name", "version_type"])[metric]
        .agg(["mean", "std"])
        .reset_index()
    )

    agg_m["version_type"] = pd.Categorical(
        agg_m["version_type"],
        categories=["baseline", "identity"],
        ordered=True
    )

    models_m = list(agg_m["model_name"].unique())
    x_m = range(len(models_m))
    width = 0.35

    baseline_means, baseline_stds = [], []
    identity_means, identity_stds = [], []

    for m in models_m:
        row_base = agg_m[(agg_m["model_name"] == m) &
                         (agg_m["version_type"] == "baseline")]
        row_id   = agg_m[(agg_m["model_name"] == m) &
                         (agg_m["version_type"] == "identity")]

        if len(row_base) == 0 or len(row_id) == 0:
            baseline_means.append(float("nan"))
            baseline_stds.append(float("nan"))
            identity_means.append(float("nan"))
            identity_stds.append(float("nan"))
            continue

        baseline_means.append(row_base["mean"].iloc[0])
        baseline_stds.append(row_base["std"].iloc[0])

        identity_means.append(row_id["mean"].iloc[0])
        identity_stds.append(row_id["std"].iloc[0])

    ax.bar(
        [i - width/2 for i in x_m],
        baseline_means,
        width,
        yerr=baseline_stds,
        capsize=4,
        label="Baseline",
    )
    ax.bar(
        [i + width/2 for i in x_m],
        identity_means,
        width,
        yerr=identity_stds,
        capsize=4,
        label="Identity-swapped",
    )

    ax.set_xticks(list(x_m))
    ax.set_xticklabels(models_m, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title(titles[metric])
    ax.set_ylabel(f"Mean {metric} (0–1)")
    ax.legend()

plt.tight_layout()
plt.savefig("fig_group1_BAP_by_model.png", dpi=300)
plt.show()