"""
X2井 THP 少样本预测对比：TabPFN vs XGBoost vs RandomForest
训练集样本数：10, 100, 500
3x3 散点图：横向按模型，纵向按样本数
"""

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['PYTHONUTF8'] = '1'
os.environ['HF_HUB_CACHE'] = os.path.join(script_dir, 'model_cache')
os.environ['HF_HOME'] = os.path.join(script_dir, 'model_cache')
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_HUB_OFFLINE'] = '0'

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

weights_dir = os.path.join(script_dir, 'tabpfn-weights')
model_path = os.path.join(weights_dir, 'tabpfn-v3-regressor-v3_default.ckpt')
from tabpfn import TabPFNRegressor

output_dir = os.path.join(script_dir, 'fewshot_comparison')
os.makedirs(output_dir, exist_ok=True)

rcParams['font.family'] = 'Times New Roman'
rcParams['axes.unicode_minus'] = False

df = pd.read_csv(os.path.join(script_dir, 'DATA.csv'))
covariate_cols = ['Qg', 'Qw', 'CHP', 'T', 'Gnet', 'Phase']

df_x2 = df[df['well_id'] == 'X2'].copy()
df_x2['timestamp'] = pd.to_datetime(df_x2['Date'], format='%Y.%m.%d')
df_x2 = df_x2.sort_values('timestamp').reset_index(drop=True)

data_clean = df_x2[covariate_cols + ['THP', 'timestamp']].dropna().reset_index(drop=True)

train_sizes = [500, 100, 10]
models = {
    'TabPFN': lambda: TabPFNRegressor(n_estimators=4, model_path=model_path, device='cuda'),
    'XGBoost': lambda: xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                        random_state=42, verbosity=0),
    'RandomForest': lambda: RandomForestRegressor(n_estimators=100, max_depth=10,
                                                  random_state=42, n_jobs=-1)
}
model_colors = {'TabPFN': '#2E86AB', 'XGBoost': '#A23B72', 'RandomForest': '#F18F01'}
model_order = ['TabPFN', 'XGBoost', 'RandomForest']

results = []

fig, axes = plt.subplots(3, 3, figsize=(12, 9))

for row, n_train in enumerate(train_sizes):
    np.random.seed(42)
    train_indices = np.random.choice(len(data_clean), size=n_train, replace=False)
    train_indices = np.sort(train_indices)
    test_indices = np.array([i for i in range(len(data_clean)) if i not in train_indices])

    train_data = data_clean.iloc[train_indices]
    test_data = data_clean.iloc[test_indices]

    X_train = train_data[covariate_cols].values
    y_train = train_data['THP'].values
    X_test = test_data[covariate_cols].values
    y_test = test_data['THP'].values
    test_timestamps = test_data['timestamp'].values

    for col, model_name in enumerate(model_order):
        ax = axes[row, col]
        model = models[model_name]()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({
            'Model': model_name,
            'n_train': n_train,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        })

        ax.scatter(y_test, y_pred, alpha=0.5, s=15, c=model_colors[model_name], edgecolors='none')
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, alpha=0.7)

        ax.set_xlim(min_val - 0.5, max_val + 0.5)
        ax.set_ylim(min_val - 0.5, max_val + 0.5)
        ax.set_aspect('equal', adjustable='box')

        ax.text(0.95, 0.05, f'RMSE={rmse:.3f}\nMAE={mae:.3f}\nR²={r2:.3f}',
                transform=ax.transAxes, fontsize=8, va='bottom', ha='right',
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='gray', boxstyle='round,pad=0.3'))

        if row == 0:
            ax.set_title(model_name, fontsize=12, fontweight='bold', pad=8)
        if col == 0:
            ax.set_ylabel(f'n={n_train}\nActual THP', fontsize=10)
        if row == 2:
            ax.set_xlabel('Predicted THP', fontsize=10)

        ax.tick_params(axis='both', labelsize=8)
        ax.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
fig_path = os.path.join(output_dir, 'x2_fewshot_comparison_3x3.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

results_df = pd.DataFrame(results)
results_df = results_df[['Model', 'n_train', 'RMSE', 'MAE', 'R2']]
csv_path = os.path.join(output_dir, 'fewshot_3x3_results.csv')
results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

print("X2 Few-shot Comparison (3x3 Grid):")
print("-" * 60)
print(results_df.to_string(index=False))
print("-" * 60)
print(f"\nPlot saved to: {fig_path}")
print(f"Results saved to: {csv_path}")