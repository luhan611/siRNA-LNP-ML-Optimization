import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from itertools import product
import plotly.graph_objects as go
import plotly.io as pio
import os
import shap

base_dir = 'your path'
data_path = 'your path'

# 自动创建结果目录，防止报错
os.makedirs(base_dir, exist_ok=True)

print("Loading data...")
data = pd.read_excel(data_path)

selected_features = [
    'Ionizable Lipid Concentration (mmol/ml)',
    'Ionizable Lipid Ratio (%)',
    'Helper Lipid Ratio (%)',
    'PEG Lipid Ratio (%)',
    'Ionizable Lipid Type',
    'Helper Lipid Type'
]

X = data[selected_features]
y_size = data['Size']
y_pdi = data['PDI']

categorical_columns = ['Ionizable Lipid Type', 'Helper Lipid Type']
numerical_columns = sorted(list(set(selected_features) - set(categorical_columns)))

encoder = OneHotEncoder(sparse_output=False, drop='first')
X_encoded_categorical = encoder.fit_transform(X[categorical_columns])

X_numerical = X[numerical_columns].values
X_encoded = np.hstack((X_numerical, X_encoded_categorical))

scaler = MinMaxScaler()
X_normalized = scaler.fit_transform(X_encoded)

print("Data preprocessing complete.")

print("Training Size model...")

gbr_size = GradientBoostingRegressor(
    learning_rate=0.05, max_depth=5, min_samples_leaf=4, n_estimators=100, subsample=0.7, random_state=42
)



gbr_size.fit(X_normalized, y_size)

print("Training PDI model...")

gbr_pdi = GradientBoostingRegressor(
    learning_rate=0.01, max_depth=5, min_samples_leaf=2, n_estimators=500, subsample=0.7, random_state=42
)
gbr_pdi.fit(X_normalized, y_pdi)


print("Generating 3D Surface Plot...")

x_values = np.linspace(0.00125, 0.01, 100)
y_values = np.linspace(0.5, 2.5, 100)
X_grid, Y_grid = np.meshgrid(x_values, y_values)

num_samples = X_grid.size
grid_df = pd.DataFrame({
    "Ionizable Lipid Concentration (mmol/ml)": X_grid.ravel(),
    "PEG Lipid Ratio (%)": Y_grid.ravel(),
    "Ionizable Lipid Ratio (%)": np.full(num_samples, 40),
    "Helper Lipid Ratio (%)": np.full(num_samples, 10),
    "Ionizable Lipid Type": np.full(num_samples, "SM-102"),
    "Helper Lipid Type": np.full(num_samples, "DSPC")
})

grid_categorical = encoder.transform(grid_df[categorical_columns])
grid_numerical = grid_df[numerical_columns].values # 强制顺序对齐
grid_encoded = np.hstack((grid_numerical, grid_categorical))
grid_normalized = scaler.transform(grid_encoded) # 注意这里是 transform，不是 fit_transform

Z_pred = gbr_size.predict(grid_normalized).reshape(X_grid.shape)

fig = go.Figure(data=[go.Surface(
    x=X_grid, y=Y_grid, z=Z_pred,
    colorscale="Viridis", opacity=0.9
)])

fig.update_layout(
    title="Predicted Size 3D Surface Plot (Fixed: SM-102, DSPC, 40:10)",
    scene=dict(
        xaxis_title="Ionizable Lipid Conc",
        yaxis_title="PEG Lipid Ratio",
        zaxis_title="Predicted Size"
    ),
    width=900, height=700
)

html_path = os.path.join(base_dir, "predicted_size_3D.html")
pio.write_html(fig, file=html_path, auto_open=False)
print(f"3D plot saved to {html_path}")


print("Running batch predictions on 800 combinations...")

combinations = list(product(
    [0.00125, 0.0025, 0.005, 0.01], # Conc
    [40, 50, 60],                   # Ion Ratio
    [4, 10, 16],                    # Helper Ratio
    [0.5, 1.5, 2.5],                # PEG Ratio
    ['SM-102', 'MC-3', 'ALC-0315', 'CKK-E12'], # Ion Type
    ['DSPC', 'DOPC']                # Helper Type
))

input_data = pd.DataFrame(combinations, columns=[
    'Ionizable Lipid Concentration (mmol/ml)',
    'Ionizable Lipid Ratio (%)',
    'Helper Lipid Ratio (%)',
    'PEG Lipid Ratio (%)',
    'Ionizable Lipid Type',
    'Helper Lipid Type'
])

input_categorical = encoder.transform(input_data[categorical_columns])
input_numerical = input_data[numerical_columns].values
input_encoded = np.hstack((input_numerical, input_categorical))
input_normalized = scaler.transform(input_encoded)

input_data['Predicted Size'] = gbr_size.predict(input_normalized)
input_data['Predicted PDI'] = gbr_pdi.predict(input_normalized)

match_cols = selected_features
input_data_round = input_data.copy()
data_round = data.copy()

for col in numerical_columns:
    input_data_round[col] = input_data_round[col].round(6)
    data_round[col] = data_round[col].round(6)

# Merge
merged_data = pd.merge(
    input_data_round,
    data_round[selected_features + ['Size', 'PDI']],
    on=selected_features,
    how='left',
    suffixes=('', '_Real')
)

merged_data.rename(columns={'Size': 'Real Size', 'PDI': 'Real PDI'}, inplace=True)

excel_path = os.path.join(base_dir, 'predicted_and_real_size_and_pdi.xlsx')
merged_data.to_excel(excel_path, index=False)
print(f"Predictions saved to {excel_path}")


print("Calculating scores and ranking...")

scaler_score = MinMaxScaler()
merged_data['Normalized Size'] = scaler_score.fit_transform(merged_data[['Predicted Size']])
merged_data['Normalized PDI'] = scaler_score.fit_transform(merged_data[['Predicted PDI']])

merged_data['Final Score'] = 0.7 * merged_data['Normalized Size'] + 0.3 * merged_data['Normalized PDI']

top_7_results = merged_data.sort_values('Final Score').groupby('Ionizable Lipid Type').head(7)
top_7_results = top_7_results.sort_values(['Ionizable Lipid Type', 'Final Score'])

top7_path = os.path.join(base_dir, 'top_7_min_values_by_ionizable_lipid_type_final.xlsx')
top_7_results.to_excel(top7_path, index=False)
print(f"Top 7 results saved to {top7_path}")


print("Generating static plots...")

# 1. Predicted vs Real Size
plt.figure(figsize=(8, 6))
mask = merged_data['Real Size'].notna()
plt.scatter(merged_data.loc[mask, 'Real Size'], merged_data.loc[mask, 'Predicted Size'], alpha=0.7)
plt.plot([merged_data['Real Size'].min(), merged_data['Real Size'].max()],
         [merged_data['Real Size'].min(), merged_data['Real Size'].max()], 'r--')
plt.xlabel('Real Size')
plt.ylabel('Predicted Size')
plt.title('Predicted vs Real Size')
plt.grid(True)
plt.savefig(os.path.join(base_dir, 'predicted_vs_real_size.png'))
plt.close()

# 2. Predicted vs Real PDI
plt.figure(figsize=(8, 6))
mask = merged_data['Real PDI'].notna()
plt.scatter(merged_data.loc[mask, 'Real PDI'], merged_data.loc[mask, 'Predicted PDI'], alpha=0.7, color='orange')
plt.plot([merged_data['Real PDI'].min(), merged_data['Real PDI'].max()],
         [merged_data['Real PDI'].min(), merged_data['Real PDI'].max()], 'r--')
plt.xlabel('Real PDI')
plt.ylabel('Predicted PDI')
plt.title('Predicted vs Real PDI')
plt.grid(True)
plt.savefig(os.path.join(base_dir, 'predicted_vs_real_pdi.png'))
plt.close()

# 3. Final Score Distribution
plt.figure(figsize=(8, 6))
plt.hist(merged_data['Final Score'], bins=30, color='skyblue', edgecolor='black')
plt.xlabel('Final Score')
plt.title('Distribution of Final Scores')
plt.savefig(os.path.join(base_dir, 'final_score_distribution.png'))
plt.close()

# 4. Feature Importance (Size)
feature_names = numerical_columns + list(encoder.get_feature_names_out(categorical_columns))
importances_size = gbr_size.feature_importances_
indices_size = np.argsort(importances_size)[::-1]

plt.figure(figsize=(10, 6))
plt.barh(np.array(feature_names)[indices_size], importances_size[indices_size], color='skyblue')
plt.xlabel('Importance')
plt.title('Feature Importance for Size')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'feature_importance_size.png'))
plt.close()

# 5. Top 7 Results Bar Chart
plt.figure(figsize=(12, 8))
sns.barplot(data=top_7_results, x=top_7_results.index, y='Final Score', hue='Ionizable Lipid Type', dodge=False)
plt.title('Top 7 Min Final Scores by Lipid Type')
plt.xlabel('Index')
plt.savefig(os.path.join(base_dir, 'top_7_results_by_lipid_type.png'))
plt.close()

# 6. Heatmap (Size)
heatmap_data = merged_data.copy()
heatmap_data['PEG_Helper_Label'] = (
    heatmap_data['PEG Lipid Ratio (%)'].astype(str) + ' | ' +
    heatmap_data['Helper Lipid Ratio (%)'].astype(str)
)

heatmap_pivot = heatmap_data.pivot_table(
    index='PEG_Helper_Label',
    columns='Ionizable Lipid Concentration (mmol/ml)',
    values='Predicted Size',
    aggfunc='mean' #
)

plt.figure(figsize=(10, 8))
sns.heatmap(heatmap_pivot, annot=True, cmap='viridis', fmt=".1f")
plt.title('Predicted Size Heatmap (Avg)\n(PEG|Helper Ratio vs Conc)')
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'predicted_size_heatmap.png'))
plt.close()

print("All tasks completed successfully!")

print("Starting SHAP analysis...")

feature_names = numerical_columns + list(encoder.get_feature_names_out(categorical_columns))

explainer_size = shap.TreeExplainer(gbr_size)
explainer_pdi = shap.TreeExplainer(gbr_pdi)

shap_values_size = explainer_size.shap_values(X_normalized)
shap_values_pdi = explainer_pdi.shap_values(X_normalized)

print("Starting SHAP analysis...")

shap_abbr_map = {
    'Ionizable Lipid Concentration (mmol/ml)': 'ILC',
    'Ionizable Lipid Ratio (%)': 'ILR',
    'Helper Lipid Ratio (%)': 'HLR',
    'PEG Lipid Ratio (%)': 'PEGLR'
}

num_numerical = len(numerical_columns)
numerical_indices = list(range(num_numerical))
numerical_names_full = [numerical_columns[i] for i in numerical_indices]
numerical_names_abbr = [shap_abbr_map.get(name, name) for name in numerical_names_full]

explainer_size = shap.TreeExplainer(gbr_size)
explainer_pdi = shap.TreeExplainer(gbr_pdi)

shap_values_size_num = explainer_size.shap_values(X_normalized)[:, numerical_indices]
shap_values_pdi_num = explainer_pdi.shap_values(X_normalized)[:, numerical_indices]
X_normalized_num = X_normalized[:, numerical_indices]

shap_df_size = pd.DataFrame(shap_values_size_num, columns=[f"SHAP_{n}" for n in numerical_names_full])
shap_df_pdi = pd.DataFrame(shap_values_pdi_num, columns=[f"SHAP_{n}" for n in numerical_names_full])
X_df_num = pd.DataFrame(X_normalized_num, columns=numerical_names_full)

with pd.ExcelWriter(os.path.join(base_dir, 'SHAP_analysis_details.xlsx')) as writer:
    pd.concat([X_df_num, shap_df_size], axis=1).to_excel(writer, sheet_name='Size_SHAP_Values', index=False)
    pd.concat([X_df_num, shap_df_pdi], axis=1).to_excel(writer, sheet_name='PDI_SHAP_Values', index=False)


def save_custom_shap(shap_vals, features, feature_names, title, filename):
    plt.figure(figsize=(5, 8))
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['font.family'] = 'sans-serif'

    shap.summary_plot(shap_vals, features, feature_names=feature_names, show=False)

    fig = plt.gcf()
    for text_obj in fig.findobj(match=plt.Text):
        text_obj.set_fontfamily('sans-serif')
        text_obj.set_name('Arial')

    # plt.title(title, fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()


save_custom_shap(shap_values_size_num, X_normalized_num, numerical_names_abbr,
                 "SHAP Summary Plot for Size", 'shap_summary_size.png')

save_custom_shap(shap_values_pdi_num, X_normalized_num, numerical_names_abbr,
                 "SHAP Summary Plot for PDI", 'shap_summary_pdi.png')

plt.figure(figsize=(5,8))
shap.summary_plot(shap_values_size_num, X_normalized_num, feature_names=numerical_names_abbr, plot_type="bar",
                  show=False)
# plt.title("Overall Feature Importance (SHAP) - Size", fontsize=14, pad=20)
fig = plt.gcf()
for text_obj in fig.findobj(match=plt.Text):
    text_obj.set_fontfamily('sans-serif')
    text_obj.set_name('Arial')
plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'shap_importance_bar_size.png'), dpi=300)
plt.close()

print(f"SHAP analysis complete. Plots (Abbreviated) and Excel (Full names) saved to {base_dir}")

print("All tasks including SHAP analysis completed successfully!")