


import os
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel, ConstantKernel as C


warnings.filterwarnings("ignore")


# ============================================================
# 0. User settings
# ============================================================

DATA_PATH = "your path"

OUT_DIR = "your path"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_COL = "PDI"

# If you want to force one final model, set it here.
# Recommended: "gbr", because it is the final PDI screening model in your screening script.
FINAL_ALGO_FOR_DIAGNOSTICS = "gbr"

N_REPEATS = 20
OUTER_SPLITS = 3
INNER_SPLITS = 5

# y-randomization settings
N_Y_RANDOMIZATION = 200
Y_RANDOMIZATION_SEED = 2027

# Use selected mode parameters for y-randomization.
# This is much faster and avoids re-running nested grid search hundreds of times.
# If you want the extremely strict version, set USE_GRID_IN_Y_RANDOMIZATION=True,
# but it will be much slower.
USE_GRID_IN_Y_RANDOMIZATION = False

EPS = 1e-12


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
        return OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", drop=None, sparse=False)


def make_jsonable_params(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = str(v)
    return out


def params_to_key(params: dict) -> str:
    p = make_jsonable_params(params)
    return json.dumps(p, sort_keys=True, ensure_ascii=False)


def mape_percent(y_true, y_pred, eps=EPS) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def spearman_monotonic_corr(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rho, _ = spearmanr(y_true, y_pred)
    if np.isnan(rho):
        rho = 0.0
    return float(rho)


def spearman_with_p(y_true, y_pred):
    rho, p = spearmanr(y_true, y_pred)
    if np.isnan(rho):
        rho = 0.0
    if np.isnan(p):
        p = 1.0
    return float(rho), float(p)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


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


def build_pipeline(model):
    return Pipeline(steps=[
        ("prep", build_preprocessor()),
        ("model", model)
    ])


def evaluate_regression(y_true, y_pred, label="model"):
    rho, p_value = spearman_with_p(y_true, y_pred)

    return {
        "model": label,
        "n": int(len(y_true)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_percent": mape_percent(y_true, y_pred),
        "Spearman_rho": rho,
        "Spearman_p_value": p_value
    }


def save_predicted_vs_observed(y_true, y_pred, out_path, title):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    min_val = np.nanmin([np.nanmin(y_true), np.nanmin(y_pred)])
    max_val = np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)])

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.75)
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=1)
    plt.xlabel("Observed PDI")
    plt.ylabel("Predicted PDI")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_residual_plot(y_true, y_pred, out_path, title):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred

    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred, residuals, alpha=0.75)
    plt.axhline(y=0, linestyle="--", linewidth=1)
    plt.xlabel("Predicted PDI")
    plt.ylabel("Residual: observed - predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_residual_histogram(residuals, out_path, title):
    plt.figure(figsize=(7, 5))
    plt.hist(residuals, bins=25, edgecolor="black")
    plt.axvline(x=0, linestyle="--", linewidth=1)
    plt.xlabel("Residual: observed - predicted")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_abs_error_by_lipid_type(df, out_path, title):
    groups = []
    labels = []

    for lipid_type, group_df in df.groupby("Ionizable Lipid Type"):
        values = group_df["absolute_error"].dropna().values
        if len(values) > 0:
            groups.append(values)
            labels.append(str(lipid_type))

    plt.figure(figsize=(8, 5))
    plt.boxplot(groups, labels=labels, showmeans=True)
    plt.xlabel("Ionizable lipid type")
    plt.ylabel("Absolute PDI error")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_y_randomization_plot(real_metric, randomized_metrics, out_path, metric_name="R2"):
    plt.figure(figsize=(7, 5))
    plt.hist(randomized_metrics, bins=25, edgecolor="black", alpha=0.8)
    plt.axvline(real_metric, linestyle="--", linewidth=2, label=f"Real {metric_name}")
    plt.xlabel(metric_name)
    plt.ylabel("Frequency")
    plt.title(f"Y-randomization control for PDI model ({metric_name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ============================================================
# 3. Load data
# ============================================================

print("Loading data...")

data = pd.read_excel(DATA_PATH)

required_cols = selected_features + [TARGET_COL]
missing_cols = [c for c in required_cols if c not in data.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

X = data[selected_features].copy()
y = data[TARGET_COL].copy()

mask = y.notna()
X = X.loc[mask].reset_index(drop=True)
y = y.loc[mask].reset_index(drop=True)

metadata = X.copy()
metadata["observed_PDI"] = y.values
metadata["sample_id"] = np.arange(len(X))

print(f"Loaded {len(X)} samples for PDI analysis.")


# ============================================================
# 4. Define models and hyperparameter grids
# ============================================================

models_and_grids = {}

models_and_grids["gbr"] = (
    GradientBoostingRegressor(random_state=42),
    {
        "model__n_estimators": [100, 300, 500],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [3, 4, 5],
        "model__subsample": [0.8, 1.0],
    }
)

models_and_grids["svr"] = (
    SVR(),
    {
        "model__kernel": ["rbf"],
        "model__C": [1, 10, 100, 500],
        "model__epsilon": [0.005, 0.01, 0.02, 0.05],
        "model__gamma": ["scale", 0.1, 0.01],
    }
)

gpr_kernel_1 = C(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.01)
gpr_kernel_2 = C(1.0) * RBF(length_scale=0.5) + WhiteKernel(noise_level=0.01)
gpr_kernel_3 = C(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.01)

models_and_grids["gpr"] = (
    GaussianProcessRegressor(normalize_y=True, random_state=42),
    {
        "model__kernel": [gpr_kernel_1, gpr_kernel_2, gpr_kernel_3],
        "model__alpha": [1e-5, 1e-3, 1e-2],
    }
)


# ============================================================
# 5. Repeated nested CV with outer-fold prediction storage
# ============================================================

fold_rows = []
prediction_rows = []
best_params_bank = {k: [] for k in models_and_grids.keys()}

print(f"Starting repeated nested CV: repeats={N_REPEATS}, outer={OUTER_SPLITS}, inner={INNER_SPLITS}")

for algo_name, (base_model, param_grid) in models_and_grids.items():
    print(f"\n========== Processing {algo_name.upper()} ==========")

    for rep in range(N_REPEATS):
        seed = 1000 + rep
        outer_cv = KFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=seed)
        inner_cv = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed + 999)

        fold_idx = 0
        rep_maes = []

        for train_idx, test_idx in outer_cv.split(X, y):
            fold_idx += 1

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipe = build_pipeline(clone(base_model))

            gs = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                cv=inner_cv,
                scoring="neg_mean_absolute_error",
                n_jobs=-1,
                verbose=0
            )

            try:
                gs.fit(X_train, y_train)
                y_pred = gs.predict(X_test)

                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                pe = mape_percent(y_test, y_pred)
                mono_rho = spearman_monotonic_corr(y_test, y_pred)

                rep_maes.append(mae)

                best_params = gs.best_params_
                best_params_bank[algo_name].append(best_params)

                fold_rows.append({
                    "algo": algo_name,
                    "repeat": rep + 1,
                    "outer_fold": fold_idx,
                    "n_test": int(len(test_idx)),
                    "outer_test_mae": float(mae),
                    "outer_test_mse": float(mse),
                    "outer_test_rmse": float(np.sqrt(mse)),
                    "outer_test_r2": float(r2),
                    "outer_test_mape_percent": float(pe),
                    "outer_test_spearman_rho": float(mono_rho),
                    "inner_best_score_mae": float(-gs.best_score_),
                    "best_params": json.dumps(make_jsonable_params(best_params), ensure_ascii=False),
                })

                for local_i, sample_idx in enumerate(test_idx):
                    obs = float(y.iloc[sample_idx])
                    pred = float(y_pred[local_i])
                    prediction_rows.append({
                        "algo": algo_name,
                        "repeat": rep + 1,
                        "outer_fold": fold_idx,
                        "sample_id": int(sample_idx),
                        "observed_PDI": obs,
                        "predicted_PDI": pred,
                        "residual": obs - pred,
                        "absolute_error": abs(obs - pred),
                        "Ionizable Lipid Type": X.iloc[sample_idx]["Ionizable Lipid Type"],
                        "Helper Lipid Type": X.iloc[sample_idx]["Helper Lipid Type"],
                        "Ionizable Lipid Concentration (mmol/ml)": X.iloc[sample_idx]["Ionizable Lipid Concentration (mmol/ml)"],
                        "Ionizable Lipid Ratio (%)": X.iloc[sample_idx]["Ionizable Lipid Ratio (%)"],
                        "Helper Lipid Ratio (%)": X.iloc[sample_idx]["Helper Lipid Ratio (%)"],
                        "PEG Lipid Ratio (%)": X.iloc[sample_idx]["PEG Lipid Ratio (%)"],
                    })

            except Exception as e:
                print(f"[{algo_name.upper()}] Rep {rep + 1} Fold {fold_idx} Error: {e}")

        if len(rep_maes) > 0:
            print(f"{algo_name.upper()} | Rep {rep + 1} | Mean MAE: {np.mean(rep_maes):.5f}")
        else:
            print(f"{algo_name.upper()} | Rep {rep + 1} | No valid folds.")


fold_df = pd.DataFrame(fold_rows)
pred_df = pd.DataFrame(prediction_rows)

if fold_df.empty or pred_df.empty:
    raise RuntimeError("No valid nested CV results were produced.")


# ============================================================
# 6. Summary tables and selected mode parameters
# ============================================================

algo_summary_df = (
    fold_df.groupby("algo")
    .agg(
        mae_mean=("outer_test_mae", "mean"),
        mae_std=("outer_test_mae", "std"),
        mse_mean=("outer_test_mse", "mean"),
        mse_std=("outer_test_mse", "std"),
        rmse_mean=("outer_test_rmse", "mean"),
        rmse_std=("outer_test_rmse", "std"),
        r2_mean=("outer_test_r2", "mean"),
        r2_std=("outer_test_r2", "std"),
        mape_mean=("outer_test_mape_percent", "mean"),
        mape_std=("outer_test_mape_percent", "std"),
        spearman_mean=("outer_test_spearman_rho", "mean"),
        spearman_std=("outer_test_spearman_rho", "std"),
        n_folds=("outer_test_mae", "count"),
    )
    .sort_values("mae_mean")
)

mode_rows = []

for algo_name, params_list in best_params_bank.items():
    if len(params_list) == 0:
        mode_rows.append({
            "algo": algo_name,
            "mode_count": 0,
            "mode_freq": 0.0,
            "mode_best_params": ""
        })
        continue

    keys = [params_to_key(p) for p in params_list]
    counter = Counter(keys)
    mode_key, mode_count = counter.most_common(1)[0]
    mode_freq = mode_count / len(params_list)

    mode_rows.append({
        "algo": algo_name,
        "mode_count": int(mode_count),
        "mode_freq": float(mode_freq),
        "mode_best_params": mode_key
    })

mode_params_df = pd.DataFrame(mode_rows).sort_values("mode_freq", ascending=False)

print("\n===== Algo Summary =====")
print(algo_summary_df)

print("\n===== Mode Params =====")
print(mode_params_df)


# ============================================================
# 7. Aggregate repeated outer-fold predictions for selected final model
# ============================================================

if FINAL_ALGO_FOR_DIAGNOSTICS not in pred_df["algo"].unique():
    raise ValueError(f"FINAL_ALGO_FOR_DIAGNOSTICS={FINAL_ALGO_FOR_DIAGNOSTICS} not found in prediction results.")

selected_pred_all = pred_df[pred_df["algo"] == FINAL_ALGO_FOR_DIAGNOSTICS].copy()

# Each sample has multiple outer-fold predictions across repeats.
# Aggregate by sample to avoid treating repeated predictions as independent data points in plots.
agg_pred = (
    selected_pred_all
    .groupby("sample_id")
    .agg(
        observed_PDI=("observed_PDI", "first"),
        predicted_PDI_mean=("predicted_PDI", "mean"),
        predicted_PDI_std=("predicted_PDI", "std"),
        Ionizable_Lipid_Type=("Ionizable Lipid Type", "first"),
        Helper_Lipid_Type=("Helper Lipid Type", "first"),
        Ionizable_Lipid_Concentration=("Ionizable Lipid Concentration (mmol/ml)", "first"),
        Ionizable_Lipid_Ratio=("Ionizable Lipid Ratio (%)", "first"),
        Helper_Lipid_Ratio=("Helper Lipid Ratio (%)", "first"),
        PEG_Lipid_Ratio=("PEG Lipid Ratio (%)", "first"),
        n_predictions=("predicted_PDI", "count")
    )
    .reset_index()
)

agg_pred["residual"] = agg_pred["observed_PDI"] - agg_pred["predicted_PDI_mean"]
agg_pred["absolute_error"] = np.abs(agg_pred["residual"])
agg_pred = agg_pred.rename(columns={"Ionizable_Lipid_Type": "Ionizable Lipid Type"})

diagnostic_metrics_df = pd.DataFrame([
    evaluate_regression(
        agg_pred["observed_PDI"],
        agg_pred["predicted_PDI_mean"],
        label=f"{FINAL_ALGO_FOR_DIAGNOSTICS.upper()} repeated nested-CV aggregated outer predictions"
    )
])


# ============================================================
# 8. Diagnostic plots
# ============================================================

print("\nSaving diagnostic plots...")

save_predicted_vs_observed(
    y_true=agg_pred["observed_PDI"],
    y_pred=agg_pred["predicted_PDI_mean"],
    out_path=os.path.join(OUT_DIR, f"pdi_predicted_vs_observed_nestedcv_{FINAL_ALGO_FOR_DIAGNOSTICS}.png"),
    title=f"PDI predicted vs observed ({FINAL_ALGO_FOR_DIAGNOSTICS.upper()}, nested CV)"
)

save_residual_plot(
    y_true=agg_pred["observed_PDI"],
    y_pred=agg_pred["predicted_PDI_mean"],
    out_path=os.path.join(OUT_DIR, f"pdi_residual_plot_nestedcv_{FINAL_ALGO_FOR_DIAGNOSTICS}.png"),
    title=f"PDI residual plot ({FINAL_ALGO_FOR_DIAGNOSTICS.upper()}, nested CV)"
)

save_residual_histogram(
    residuals=agg_pred["residual"],
    out_path=os.path.join(OUT_DIR, f"pdi_residual_histogram_nestedcv_{FINAL_ALGO_FOR_DIAGNOSTICS}.png"),
    title=f"PDI residual distribution ({FINAL_ALGO_FOR_DIAGNOSTICS.upper()}, nested CV)"
)

save_abs_error_by_lipid_type(
    df=agg_pred,
    out_path=os.path.join(OUT_DIR, f"pdi_absolute_error_by_ionizable_lipid_type_nestedcv_{FINAL_ALGO_FOR_DIAGNOSTICS}.png"),
    title=f"PDI absolute error by ionizable lipid type ({FINAL_ALGO_FOR_DIAGNOSTICS.upper()})"
)


# ============================================================
# 9. Error analysis stratified by ionizable lipid type
# ============================================================

print("Calculating stratified error by ionizable lipid type...")

stratified_rows = []

for lipid_type, group_df in agg_pred.groupby("Ionizable Lipid Type"):
    if len(group_df) >= 2:
        group_r2 = r2_score(group_df["observed_PDI"], group_df["predicted_PDI_mean"])
        group_rho, group_rho_p = spearman_with_p(group_df["observed_PDI"], group_df["predicted_PDI_mean"])
    else:
        group_r2 = np.nan
        group_rho = np.nan
        group_rho_p = np.nan

    stratified_rows.append({
        "algo": FINAL_ALGO_FOR_DIAGNOSTICS,
        "Ionizable Lipid Type": lipid_type,
        "n": int(len(group_df)),
        "MAE": float(mean_absolute_error(group_df["observed_PDI"], group_df["predicted_PDI_mean"])),
        "MSE": float(mean_squared_error(group_df["observed_PDI"], group_df["predicted_PDI_mean"])),
        "RMSE": rmse(group_df["observed_PDI"], group_df["predicted_PDI_mean"]),
        "R2": group_r2,
        "Spearman_rho": group_rho,
        "Spearman_p_value": group_rho_p,
        "Mean_absolute_error": float(group_df["absolute_error"].mean()),
        "Median_absolute_error": float(group_df["absolute_error"].median()),
        "Mean_residual": float(group_df["residual"].mean()),
        "Median_residual": float(group_df["residual"].median())
    })

stratified_error_df = pd.DataFrame(stratified_rows)


# ============================================================
# 10. Y-randomization / permutation control
# ============================================================

print("\nRunning y-randomization control...")

# Get mode best params for selected final model.
selected_mode = mode_params_df.loc[mode_params_df["algo"] == FINAL_ALGO_FOR_DIAGNOSTICS]

if selected_mode.empty:
    raise ValueError(f"No mode parameters found for {FINAL_ALGO_FOR_DIAGNOSTICS}")

mode_best_params_json = selected_mode["mode_best_params"].iloc[0]
mode_best_params = json.loads(mode_best_params_json)

base_model_for_y, param_grid_for_y = models_and_grids[FINAL_ALGO_FOR_DIAGNOSTICS]

outer_cv_for_y = KFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=1234)
rng_y = np.random.default_rng(Y_RANDOMIZATION_SEED)

real_y_metrics = evaluate_regression(
    agg_pred["observed_PDI"],
    agg_pred["predicted_PDI_mean"],
    label="Real PDI model"
)

y_randomization_rows = []

for i in range(N_Y_RANDOMIZATION):
    y_random = pd.Series(rng_y.permutation(y.values))

    if USE_GRID_IN_Y_RANDOMIZATION:
        # Slow but strict: repeats hyperparameter search under randomized y.
        # This is usually unnecessary unless the reviewer specifically asks for full nested permutation testing.
        inner_cv_for_y = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=Y_RANDOMIZATION_SEED + i)

        pipe_y = build_pipeline(clone(base_model_for_y))
        estimator_y = GridSearchCV(
            estimator=pipe_y,
            param_grid=param_grid_for_y,
            cv=inner_cv_for_y,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
            verbose=0
        )
    else:
        # Faster and cleaner: use the selected final model and mode parameters.
        estimator_y = build_pipeline(clone(base_model_for_y))
        estimator_y.set_params(**mode_best_params)

    y_random_pred = cross_val_predict(
        estimator_y,
        X,
        y_random,
        cv=outer_cv_for_y,
        n_jobs=-1
    )

    random_metrics = evaluate_regression(
        y_random,
        y_random_pred,
        label=f"Y-randomization {i + 1}"
    )

    y_randomization_rows.append(random_metrics)

    if (i + 1) % 25 == 0:
        print(f"Y-randomization {i + 1}/{N_Y_RANDOMIZATION} completed")

y_randomization_df = pd.DataFrame(y_randomization_rows)

y_randomization_summary_df = pd.DataFrame([{
    "algo": FINAL_ALGO_FOR_DIAGNOSTICS,
    "n_randomizations": N_Y_RANDOMIZATION,
    "use_grid_in_y_randomization": USE_GRID_IN_Y_RANDOMIZATION,
    "real_R2": real_y_metrics["R2"],
    "randomized_R2_mean": float(y_randomization_df["R2"].mean()),
    "randomized_R2_std": float(y_randomization_df["R2"].std()),
    "randomized_R2_95_percentile": float(np.percentile(y_randomization_df["R2"], 95)),
    "real_MAE": real_y_metrics["MAE"],
    "randomized_MAE_mean": float(y_randomization_df["MAE"].mean()),
    "randomized_MAE_std": float(y_randomization_df["MAE"].std()),
    "real_Spearman_rho": real_y_metrics["Spearman_rho"],
    "randomized_Spearman_mean": float(y_randomization_df["Spearman_rho"].mean()),
    "randomized_Spearman_std": float(y_randomization_df["Spearman_rho"].std()),
    "randomized_Spearman_95_percentile": float(np.percentile(y_randomization_df["Spearman_rho"], 95))
}])

save_y_randomization_plot(
    real_metric=real_y_metrics["R2"],
    randomized_metrics=y_randomization_df["R2"],
    out_path=os.path.join(OUT_DIR, f"pdi_y_randomization_r2_{FINAL_ALGO_FOR_DIAGNOSTICS}.png"),
    metric_name="R2"
)

save_y_randomization_plot(
    real_metric=real_y_metrics["Spearman_rho"],
    randomized_metrics=y_randomization_df["Spearman_rho"],
    out_path=os.path.join(OUT_DIR, f"pdi_y_randomization_spearman_{FINAL_ALGO_FOR_DIAGNOSTICS}.png"),
    metric_name="Spearman rho"
)


# ============================================================
# 11. Save results
# ============================================================

print("\nSaving Excel results...")

out_excel = os.path.join(OUT_DIR, "pdi_nestedcv_diagnostics_and_y_randomization.xlsx")

with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
    fold_df.to_excel(writer, sheet_name="fold_metrics", index=False)
    algo_summary_df.to_excel(writer, sheet_name="algo_summary")
    mode_params_df.to_excel(writer, sheet_name="mode_params", index=False)
    pred_df.to_excel(writer, sheet_name="outer_fold_predictions_all", index=False)
    selected_pred_all.to_excel(writer, sheet_name="selected_all_predictions", index=False)
    agg_pred.to_excel(writer, sheet_name="selected_aggregated_pred", index=False)
    diagnostic_metrics_df.to_excel(writer, sheet_name="diagnostic_metrics", index=False)
    stratified_error_df.to_excel(writer, sheet_name="stratified_error", index=False)
    y_randomization_df.to_excel(writer, sheet_name="y_randomization_all", index=False)
    y_randomization_summary_df.to_excel(writer, sheet_name="y_randomization_summary", index=False)

# Save parameters
analysis_params = {
    "data_path": DATA_PATH,
    "target_col": TARGET_COL,
    "selected_features": selected_features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "n_repeats": N_REPEATS,
    "outer_splits": OUTER_SPLITS,
    "inner_splits": INNER_SPLITS,
    "final_algo_for_diagnostics": FINAL_ALGO_FOR_DIAGNOSTICS,
    "mode_best_params_for_final_algo": mode_best_params,
    "n_y_randomization": N_Y_RANDOMIZATION,
    "use_grid_in_y_randomization": USE_GRID_IN_Y_RANDOMIZATION,
    "note": "Diagnostic plots are based on repeated nested-CV outer-fold predictions aggregated per sample."
}

with open(os.path.join(OUT_DIR, "pdi_nestedcv_diagnostics_parameters.json"), "w", encoding="utf-8") as f:
    json.dump(analysis_params, f, indent=4, ensure_ascii=False)

print("\nAll nested-CV diagnostics and y-randomization analyses completed.")
print(f"Results saved to: {OUT_DIR}")
print(f"Main Excel file: {out_excel}")
