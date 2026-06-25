"""
所有井 THP 三模型对比：三折交叉验证
TabPFN vs XGBoost vs RandomForest
输出：指标汇总CSV + 学术对比图表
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
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

weights_dir = os.path.join(script_dir, 'tabpfn-weights')
model_path = os.path.join(weights_dir, 'tabpfn-v3-regressor-v3_default.ckpt')
from tabpfn import TabPFNRegressor

output_dir = os.path.join(script_dir, 'model_comparison_results')
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(os.path.join(script_dir, 'DATA.csv'))
wells = sorted(df['well_id'].unique().tolist(), key=lambda x: int(x.replace('X', '')))
covariate_cols = ['Qg', 'Qw', 'CHP', 'T', 'Gnet', 'Phase']

models = {
    'TabPFN': lambda: TabPFNRegressor(n_estimators=4, model_path=model_path, device='cuda'),
    'XGBoost': lambda: xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                        random_state=42, n_jobs=-1, verbosity=0),
    'RandomForest': lambda: RandomForestRegressor(n_estimators=100, max_depth=10,
                                                   random_state=42, n_jobs=-1)
}

results = {name: [] for name in models.keys()}

for well_id in wells:
    df_well = df[df['well_id'] == well_id].copy()
    df_well = df_well.sort_values('timestamp' if 'timestamp' in df_well.columns else 'Date').reset_index(drop=True)
    data_clean = df_well[covariate_cols + ['THP']].dropna()

    if len(data_clean) < 50:
        print(f"Skipping {well_id}: too few samples ({len(data_clean)})")
        continue

    X = data_clean[covariate_cols].values
    y = data_clean['THP'].values
    kfold = KFold(n_splits=3, shuffle=True, random_state=42)

    for model_name, model_fn in models.items():
        model = model_fn()
        y_pred = cross_val_predict(model, X, y, cv=kfold)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        results[model_name].append({
            'well': well_id, 'RMSE': rmse, 'MAE': mae, 'R2': r2, 'n_samples': len(y)
        })
    print(f"{well_id} completed")

results_df = pd.concat([
    pd.DataFrame(results['TabPFN']).assign(Model='TabPFN'),
    pd.DataFrame(results['XGBoost']).assign(Model='XGBoost'),
    pd.DataFrame(results['RandomForest']).assign(Model='RandomForest')
], ignore_index=True)

results_df = results_df.sort_values(['well', 'Model'])
csv_path = os.path.join(output_dir, 'model_comparison_results.csv')
results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

pivot_rmse = results_df.pivot(index='well', columns='Model', values='RMSE')[['TabPFN', 'XGBoost', 'RandomForest']]
pivot_r2 = results_df.pivot(index='well', columns='Model', values='R2')[['TabPFN', 'XGBoost', 'RandomForest']]

pivot_rmse = pivot_rmse.sort_index(key=lambda x: x.str.replace('X', '').astype(int))
pivot_r2 = pivot_r2.sort_index(key=lambda x: x.str.replace('X', '').astype(int))

print("\n" + "=" * 60)
print("RMSE Comparison (lower is better):")
print(pivot_rmse.round(4).to_string())
print("\nR2 Comparison (higher is better):")
print(pivot_r2.round(4).to_string())

print("\n" + "=" * 60)
print("Average Results:")
avg_df = results_df.groupby('Model')[['RMSE', 'MAE', 'R2']].mean()
print(avg_df.round(4).to_string())

rcParams['font.family'] = 'Times New Roman'
rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

model_colors = {'TabPFN': '#2E86AB', 'XGBoost': '#A23B72', 'RandomForest': '#F18F01'}
model_markers = {'TabPFN': 'o', 'XGBoost': 's', 'RandomForest': '^'}

x = np.arange(len(pivot_rmse.index))
width = 0.25

ax1 = axes[0]
for i, model in enumerate(['TabPFN', 'XGBoost', 'RandomForest']):
    ax1.bar(x + i * width, pivot_rmse[model], width, label=model, color=model_colors[model], alpha=0.85)
ax1.set_xlabel('Well', fontsize=12)
ax1.set_ylabel('RMSE', fontsize=12)
ax1.set_title('RMSE Comparison', fontsize=13, fontweight='bold')
ax1.set_xticks(x + width)
ax1.set_xticklabels(pivot_rmse.index, rotation=45, ha='right', fontsize=9)
ax1.legend(loc='lower right', fontsize=10)
ax1.grid(True, axis='y', linestyle='--', alpha=0.5)

ax2 = axes[1]
for i, model in enumerate(['TabPFN', 'XGBoost', 'RandomForest']):
    ax2.bar(x + i * width, pivot_r2[model], width, label=model, color=model_colors[model], alpha=0.85)
ax2.set_xlabel('Well', fontsize=12)
ax2.set_ylabel('R²', fontsize=12)
ax2.set_title('R² Comparison', fontsize=13, fontweight='bold')
ax2.set_xticks(x + width)
ax2.set_xticklabels(pivot_r2.index, rotation=45, ha='right', fontsize=9)
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(True, axis='y', linestyle='--', alpha=0.5)

avg_metrics = results_df.groupby('Model')[['RMSE', 'MAE', 'R2']].mean()
avg_metrics_normalized = avg_metrics.copy()
for col in ['RMSE', 'MAE']:
    avg_metrics_normalized[col] = (avg_metrics[col] - avg_metrics[col].min()) / (avg_metrics[col].max() - avg_metrics[col].min())
avg_metrics_normalized['R2'] = (avg_metrics['R2'] - avg_metrics['R2'].min()) / (avg_metrics['R2'].max() - avg_metrics['R2'].min())

categories = ['RMSE', 'MAE', 'R²']
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

ax3 = axes[2]
ax3 = plt.subplot(133, polar=True)
for model in ['TabPFN', 'XGBoost', 'RandomForest']:
    values = [1 - avg_metrics_normalized.loc[model, 'RMSE'],
              1 - avg_metrics_normalized.loc[model, 'MAE'],
              avg_metrics_normalized.loc[model, 'R2']]
    values += values[:1]
    ax3.plot(angles, values, 'o-', linewidth=2, label=model, color=model_colors[model])
    ax3.fill(angles, values, alpha=0.15, color=model_colors[model])
ax3.set_xticks(angles[:-1])
ax3.set_xticklabels(categories, fontsize=11)
ax3.set_title('Average Metrics Radar\n(normalized)', fontsize=12, fontweight='bold', pad=20)
ax3.legend(loc='lower right', bbox_to_anchor=(0.95, 0.05), fontsize=10)
ax3.set_ylim(0, 1)

plt.suptitle('THP Prediction: Model Comparison (3-Fold CV, X1-X19)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig_path = os.path.join(output_dir, 'model_comparison_chart.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nResults saved to: {csv_path}")
print(f"Chart saved to: {fig_path}")