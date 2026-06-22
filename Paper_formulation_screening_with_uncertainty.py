

import os
import json
import warnings
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor


warnings.filterwarnings("ignore")


# ============================================================
# 0. User settings
# ============================================================

BASE_DIR = "your path"
DATA_PATH = "your path"

os.makedirs(BASE_DIR, exist_ok=True)

RANDOM_SEED = 42
N_BOOTSTRAPS = 500
BOOTSTRAP_RANDOM_SEED = 2026

PDI_THRESHOLD = 0.2


# ============================================================
# 1. Feature definitions
# ============================================================

selected_features = [
    "Ionizable Lipid Concentration (mmol/ml)",
    "Ionizable Lipid Ratio (%)",
    "Helper Lipid Ratio (%)",
    "PEG Lipid Ratio (%)",
    "Ionizable Lipid Type",
    "Helper Lipid Type"
]

numeric_features = [
    "Ionizable Lipid Concentration (mmol/ml)",
    "Ionizable Lipid Ratio (%)",
    "Helper Lipid Ratio (%)",
    "PEG Lipid Ratio (%)"
]

categorical_features = [
    "Ionizable Lipid Type",
    "Helper Lipid Type"
]


# ============================================================
# 2. Helper functions
# ============================================================

def make_onehot_encoder():
    """
    Compatible OneHotEncoder for different sklearn versions.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)


def build_preprocessor():
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_onehot_encoder())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop",
        sparse_threshold=0
    )

    return preprocessor


def build_size_model(random_state=RANDOM_SEED):
    """
    Final Size model from your original formulation screening script.
    """
    return GradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=5,
        min_samples_leaf=4,
        n_estimators=100,
        subsample=0.7,
        random_state=random_state
    )


def build_pdi_model(random_state=RANDOM_SEED):
    """
    Final PDI model from your original formulation screening script.
    """
    return GradientBoostingRegressor(
        learning_rate=0.01,
        max_depth=5,
        min_samples_leaf=2,
        n_estimators=500,
        subsample=0.7,
        random_state=random_state
    )


def build_pipeline(model):
    return Pipeline(steps=[
        ("prep", build_preprocessor()),
        ("model", model)
    ])


def save_candidate_uncertainty_plots(candidate_df, out_dir):
    """
    These plots summarize uncertainty over the full candidate space only.
    They do not focus on Top 7 and do not change the screening rule.
    """

    # 1. Distribution of bootstrap 95% interval width
    plt.figure(figsize=(7, 5))
    plt.hist(candidate_df["PDI Bootstrap 95 Width"], bins=30, edgecolor="black")
    plt.xlabel("PDI bootstrap 95% interval width")
    plt.ylabel("Frequency")
    plt.title("PDI model-based uncertainty across candidate formulations")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pdi_bootstrap_95_width_distribution_all_candidates.png"), dpi=300)
    plt.close()

    # 2. Predicted PDI vs uncertainty width
    plt.figure(figsize=(7, 5))
    plt.scatter(
        candidate_df["Predicted PDI"],
        candidate_df["PDI Bootstrap 95 Width"],
        alpha=0.75
    )
    plt.axvline(x=PDI_THRESHOLD, linestyle="--", linewidth=1)
    plt.xlabel("Predicted PDI")
    plt.ylabel("PDI bootstrap 95% interval width")
    plt.title("Predicted PDI vs model-based uncertainty")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "predicted_pdi_vs_uncertainty_width_all_candidates.png"), dpi=300)
    plt.close()

    # 3. PDI bootstrap mean vs upper 95
    plt.figure(figsize=(7, 5))
    plt.scatter(
        candidate_df["PDI Bootstrap Mean"],
        candidate_df["PDI Bootstrap Upper 95"],
        alpha=0.75
    )
    plt.axhline(y=PDI_THRESHOLD, linestyle="--", linewidth=1)
    plt.axvline(x=PDI_THRESHOLD, linestyle="--", linewidth=1)
    plt.xlabel("PDI bootstrap mean")
    plt.ylabel("PDI bootstrap upper 95%")
    plt.title("PDI bootstrap mean vs upper 95% bound")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pdi_bootstrap_mean_vs_upper95_all_candidates.png"), dpi=300)
    plt.close()


# ============================================================
# 3. Load data
# ============================================================

print("Loading data...")

data = pd.read_excel(DATA_PATH)

required_cols = selected_features + ["Size", "PDI"]
missing_cols = [c for c in required_cols if c not in data.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

data_model = data[required_cols].copy()
data_model = data_model.dropna(subset=["Size", "PDI"]).reset_index(drop=True)

X = data_model[selected_features].copy()
y_size = data_model["Size"].copy()
y_pdi = data_model["PDI"].copy()

print(f"Loaded {len(data_model)} training samples.")


# ============================================================
# 4. Train final models on all available data
# ============================================================

print("Training final Size and PDI models...")

size_pipe = build_pipeline(build_size_model())
pdi_pipe = build_pipeline(build_pdi_model())

size_pipe.fit(X, y_size)
pdi_pipe.fit(X, y_pdi)

print("Final models trained.")


# ============================================================
# 5. Generate candidate formulation space
# ============================================================

print("Generating candidate formulation combinations...")

combinations = list(product(
    [0.00125, 0.0025, 0.005, 0.01],
    [40, 50, 60],
    [4, 10, 16],
    [0.5, 1.5, 2.5],
    ["SM-102", "MC-3", "ALC-0315", "CKK-E12"],
    ["DSPC", "DOPC"]
))

input_data = pd.DataFrame(combinations, columns=selected_features)

print(f"Generated {len(input_data)} candidate formulations.")


# ============================================================
# 6. Predict Size and PDI for all candidates
# ============================================================

print("Predicting Size and PDI for candidate formulations...")

input_data["Predicted Size"] = size_pipe.predict(input_data)
input_data["Predicted PDI"] = pdi_pipe.predict(input_data)


# ============================================================
# 7. Bootstrap uncertainty estimation for PDI across all candidates
# ============================================================

print("Running bootstrap uncertainty estimation for PDI...")
print(f"N_BOOTSTRAPS = {N_BOOTSTRAPS}")

rng = np.random.default_rng(BOOTSTRAP_RANDOM_SEED)

n_train = len(X)
n_candidates = len(input_data)

pdi_bootstrap_predictions = np.zeros((N_BOOTSTRAPS, n_candidates), dtype=float)

for b in range(N_BOOTSTRAPS):
    boot_idx = rng.choice(n_train, size=n_train, replace=True)

    X_boot = X.iloc[boot_idx].reset_index(drop=True)
    y_boot = y_pdi.iloc[boot_idx].reset_index(drop=True)

    boot_pipe = build_pipeline(build_pdi_model(random_state=BOOTSTRAP_RANDOM_SEED + b))
    boot_pipe.fit(X_boot, y_boot)

    pdi_bootstrap_predictions[b, :] = boot_pipe.predict(input_data)

    if (b + 1) % 50 == 0:
        print(f"Bootstrap {b + 1}/{N_BOOTSTRAPS} completed")

input_data["PDI Bootstrap Mean"] = np.mean(pdi_bootstrap_predictions, axis=0)
input_data["PDI Bootstrap Std"] = np.std(pdi_bootstrap_predictions, axis=0)
input_data["PDI Bootstrap Lower 95"] = np.percentile(pdi_bootstrap_predictions, 2.5, axis=0)
input_data["PDI Bootstrap Upper 95"] = np.percentile(pdi_bootstrap_predictions, 97.5, axis=0)
input_data["PDI Bootstrap 95 Width"] = (
    input_data["PDI Bootstrap Upper 95"] - input_data["PDI Bootstrap Lower 95"]
)

input_data["Predicted PDI <= 0.2"] = input_data["Predicted PDI"] <= PDI_THRESHOLD
input_data["PDI Bootstrap Mean <= 0.2"] = input_data["PDI Bootstrap Mean"] <= PDI_THRESHOLD
input_data["PDI Upper 95 <= 0.2"] = input_data["PDI Bootstrap Upper 95"] <= PDI_THRESHOLD
input_data["PDI Interval Crosses 0.2"] = (
    (input_data["PDI Bootstrap Lower 95"] <= PDI_THRESHOLD) &
    (input_data["PDI Bootstrap Upper 95"] >= PDI_THRESHOLD)
)

uncertainty_summary_df = pd.DataFrame([{
    "model": "Final PDI GradientBoostingRegressor",
    "n_bootstraps": N_BOOTSTRAPS,
    "n_candidates": len(input_data),
    "mean_pdi_bootstrap_std": float(input_data["PDI Bootstrap Std"].mean()),
    "median_pdi_bootstrap_std": float(input_data["PDI Bootstrap Std"].median()),
    "mean_pdi_95_width": float(input_data["PDI Bootstrap 95 Width"].mean()),
    "median_pdi_95_width": float(input_data["PDI Bootstrap 95 Width"].median()),
    "n_predicted_pdi_below_0.2": int(input_data["Predicted PDI <= 0.2"].sum()),
    "n_bootstrap_mean_below_0.2": int(input_data["PDI Bootstrap Mean <= 0.2"].sum()),
    "n_upper_95_below_0.2": int(input_data["PDI Upper 95 <= 0.2"].sum()),
    "n_interval_crosses_0.2": int(input_data["PDI Interval Crosses 0.2"].sum()),
    "note": "Bootstrap intervals represent model-based predictive uncertainty, not experimental replicate uncertainty."
}])

print("Bootstrap uncertainty estimation completed.")


# ============================================================
# 8. Match real values if candidate exists in experimental data
# ============================================================

print("Merging real Size/PDI values if available...")

input_data_round = input_data.copy()
data_round = data_model.copy()

for col in numeric_features:
    input_data_round[col] = input_data_round[col].round(6)
    data_round[col] = data_round[col].round(6)

merged_data = pd.merge(
    input_data_round,
    data_round[selected_features + ["Size", "PDI"]],
    on=selected_features,
    how="left",
    suffixes=("", "_Real")
)

merged_data.rename(columns={
    "Size": "Real Size",
    "PDI": "Real PDI"
}, inplace=True)


# ============================================================
# 9. Preserve original score and original Top 7 selection
# ============================================================

print("Calculating original Final Score and original Top 7...")

scaler_score = MinMaxScaler()

merged_data["Normalized Size"] = scaler_score.fit_transform(merged_data[["Predicted Size"]])
merged_data["Normalized PDI"] = scaler_score.fit_transform(merged_data[["Predicted PDI"]])

# Original scoring rule. Do not change.
merged_data["Final Score"] = (
    0.7 * merged_data["Normalized Size"] +
    0.3 * merged_data["Normalized PDI"]
)

# Original Top 7 selection. Do not change.
top_7_results = (
    merged_data
    .sort_values("Final Score")
    .groupby("Ionizable Lipid Type")
    .head(7)
    .sort_values(["Ionizable Lipid Type", "Final Score"])
    .reset_index(drop=True)
)


# ============================================================
# 10. Save plots for full candidate uncertainty only
# ============================================================

print("Saving candidate-space uncertainty plots...")

save_candidate_uncertainty_plots(merged_data, BASE_DIR)


# ============================================================
# 11. Save results
# ============================================================

print("Saving Excel outputs...")

main_excel_path = os.path.join(BASE_DIR, "predicted_and_real_size_and_pdi_with_uncertainty.xlsx")
top7_path = os.path.join(BASE_DIR, "top_7_min_values_by_ionizable_lipid_type_final.xlsx")
uncertainty_summary_path = os.path.join(BASE_DIR, "pdi_bootstrap_uncertainty_summary.xlsx")

merged_data.to_excel(main_excel_path, index=False)
top_7_results.to_excel(top7_path, index=False)
uncertainty_summary_df.to_excel(uncertainty_summary_path, index=False)

# Save bootstrap prediction matrix separately because it can be large.
bootstrap_npz_path = os.path.join(BASE_DIR, "pdi_bootstrap_predictions_all_candidates.npz")
np.savez_compressed(
    bootstrap_npz_path,
    pdi_bootstrap_predictions=pdi_bootstrap_predictions
)

# Save parameters for reproducibility.
params_used = {
    "data_path": DATA_PATH,
    "base_dir": BASE_DIR,
    "features": selected_features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "size_model": {
        "model": "GradientBoostingRegressor",
        "learning_rate": 0.05,
        "max_depth": 5,
        "min_samples_leaf": 4,
        "n_estimators": 100,
        "subsample": 0.7,
        "random_state": RANDOM_SEED
    },
    "pdi_model": {
        "model": "GradientBoostingRegressor",
        "learning_rate": 0.01,
        "max_depth": 5,
        "min_samples_leaf": 2,
        "n_estimators": 500,
        "subsample": 0.7,
        "random_state": RANDOM_SEED
    },
    "n_bootstraps": N_BOOTSTRAPS,
    "bootstrap_random_seed": BOOTSTRAP_RANDOM_SEED,
    "pdi_threshold": PDI_THRESHOLD,
    "original_score": "Final Score = 0.7 * Normalized Size + 0.3 * Normalized PDI",
    "top7_rule": "Sort by original Final Score and select top 7 within each Ionizable Lipid Type",
    "important_note": "Uncertainty estimation was added for the full candidate space only. It was not used to redefine the original Top 7 selection."
}

with open(os.path.join(BASE_DIR, "screening_uncertainty_parameters.json"), "w", encoding="utf-8") as f:
    json.dump(params_used, f, indent=4, ensure_ascii=False)

print("\nAll screening and uncertainty analyses completed.")
print(f"Main candidate prediction file: {main_excel_path}")
print(f"Original Top 7 file: {top7_path}")
print(f"Uncertainty summary file: {uncertainty_summary_path}")
print(f"Bootstrap matrix: {bootstrap_npz_path}")
print(f"Results saved to: {BASE_DIR}")
