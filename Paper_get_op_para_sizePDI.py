import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr
from collections import Counter # 用于统计最高频参数
import warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel

warnings.filterwarnings('ignore')

# --- 1. 数据加载与预处理 ---
data_path = '/home/luhan/ucd/AIForm_py/Dataset/200/merged_quantified_results_with_SizePDI.xlsx'
save_path = '/home/luhan/ucd/AIForm_py/Results/200Dataset/Paper/'
data = pd.read_excel(data_path)

selected_features = [
    'Ionizable Lipid Concentration (mmol/ml)', 'Ionizable Lipid Ratio (%)',
    'Helper Lipid Ratio (%)', 'PEG Lipid Ratio (%)',
    'Ionizable Lipid Type', 'Helper Lipid Type'
]

X_encoded = pd.get_dummies(data[selected_features], drop_first=True)
targets = ['Size', 'PDI']

all_runs_metrics = []
cv_fold_details = []

# --- 2. 模型与参数配置 ---
model_configs = {
    'GBR': {
        'model': GradientBoostingRegressor(random_state=42),
        'params': {
            "n_estimators": [100, 300, 500],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 4, 5],
            "subsample": [0.7, 0.85, 1.0],
            "min_samples_leaf": [2, 4]
        }
    },
    'GPR': {
        'model': GaussianProcessRegressor(normalize_y=True, random_state=42),
        'params': {
            'kernel': [
                C(1.0) * RBF(length_scale=1.0),
                C(1.0) * RBF(length_scale=10.0),
                C(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.01),
                C(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
            ],
            'alpha': [1e-10, 1e-5, 1e-2]
        }
    },
    'XGBR': {
        'model': xgb.XGBRegressor(random_state=42, objective='reg:squarederror'),
        'params': {
            "n_estimators": [100, 300, 500],
            "learning_rate": [0.01, 0.1],
            "max_depth": [3, 4, 5],
            "reg_alpha": [0, 1],
            "reg_lambda": [1, 5]
        }
    },
    'RF': {
        'model': RandomForestRegressor(random_state=42),
        'params': {
            "n_estimators": [100, 300, 500],
            "max_depth": [5, 10, None],
            "min_samples_leaf": [1, 2, 4]
        }
    },
    'SVR': {
        'model': SVR(),
        'params': {
            'C': [0.1, 1, 10, 100],
            'epsilon': [0.005, 0.01, 0.05],
            'gamma': ['scale', 0.1, 0.01]
        }
    },
    'MLP': {
        'model': MLPRegressor(random_state=42, max_iter=3000, early_stopping=True),
        'params': {
            'hidden_layer_sizes': [(32,), (64,), (32, 16)],
            'activation': ['tanh', 'relu'],
            'solver': ['lbfgs'],
            'alpha': [0.01, 0.1, 1.0]
        }
    },
    'PureLinear': {
        'model': LinearRegression(),
        'params': {}
    }
}

# --- 3. 训练与重复评估循环 ---
num_repeats = 10

for run in range(num_repeats):
    print(f"\n========== 独立运行 {run + 1}/{num_repeats} ==========")
    for target_col in targets:
        y = data[target_col]
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=0.2, random_state=42 + run
        )

        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        cv_strategy = KFold(n_splits=10, shuffle=True, random_state=100)

        for model_name, config in model_configs.items():
            grid = GridSearchCV(config['model'], config['params'], cv=cv_strategy,
                                scoring='neg_mean_absolute_error', n_jobs=-1)
            grid.fit(X_train_scaled, y_train)

            # 提取折分细节
            best_idx = grid.best_index_
            for fold_idx in range(10):
                fold_mae = -grid.cv_results_[f'split{fold_idx}_test_score'][best_idx]
                cv_fold_details.append({
                    'Run': run + 1, 'Target': target_col, 'Model': model_name,
                    'Fold': fold_idx + 1, 'MAE': fold_mae
                })

            # 测试集评估
            y_pred = grid.best_estimator_.predict(X_test_scaled)
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            corr, _ = spearmanr(y_test, y_pred)
            pe = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-9))) * 100

            all_runs_metrics.append({
                'Run': run + 1, 'Target': target_col, 'Model': model_name,
                'Test_MAE': mae, 'Test_MSE': mse, 'Test_PE(%)': pe,
                'Test_R2': r2, 'Test_Spearman': corr,
                'Best_Params': str(grid.best_params_) # 保持字符串形式以便后续统计
            })

# --- 4. 统计汇总与保存 (包含最高频参数保存) ---
detailed_cv_df = pd.DataFrame(cv_fold_details)
test_metrics_df = pd.DataFrame(all_runs_metrics)

# 定义获取众数（出现频率最高的值）的函数
def get_most_frequent(series):
    return Counter(series).most_common(1)[0][0]

# 计算各指标均值、标准差，并提取最高频参数
summary_results = test_metrics_df.groupby(['Target', 'Model']).agg({
    'Test_MAE': ['mean', 'std'],
    'Test_MSE': ['mean', 'std'],
    'Test_PE(%)': ['mean', 'std'],
    'Test_R2': ['mean', 'std'],
    'Test_Spearman': ['mean', 'std'],
    'Best_Params': get_most_frequent # 获取 10 次运行中最常出现的参数组合
})

# 扁平化多层级列名
summary_results.columns = ['_'.join(col).strip() for col in summary_results.columns.values]
summary_results = summary_results.reset_index()

# 保存结果
with pd.ExcelWriter(save_path + 'Lipid_Nano_Performance_with_BestParams.xlsx') as writer:
    summary_results.to_excel(writer, sheet_name='Summary_Average', index=False)
    test_metrics_df.to_excel(writer, sheet_name='Detailed_10_Runs', index=False)
    detailed_cv_df.to_excel(writer, sheet_name='Detailed_CV_Folds', index=False)

print(f"\n[完成] 汇总表已包含最高频参数 (Best_Params_get_most_frequent)")

# --- 5. 可视化 (略，同前) ---