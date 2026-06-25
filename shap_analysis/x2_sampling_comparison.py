"""
X2井 TabPFN 少样本预测：THP区间采样对比
三种情形：
1. THP < 25 随机取10个样本
2. THP > 25 随机取10个样本
3. THP < 25 取5个 + THP > 25 取5个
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

low_thp = data_clean[data_clean['THP'] < 25].reset_index(drop=True)
high_thp = data_clean[data_clean['THP'] >= 25].reset_index(drop=True)

print(f"Low THP (< 25): {len(low_thp)} samples, range [{low_thp['THP'].min():.2f}, {low_thp['THP'].max():.2f}]")
print(f"High THP (>= 25): {len(high_thp)} samples, range [{high_thp['THP'].min():.2f}, {high_thp['THP'].max():.2f}]")

scenarios = [
    ('(a) Low THP (< 25)', low_thp, 10, 0),
    ('(b) High THP (>= 25)', high_thp, 10, 0),
    ('(c) Mixed: 5 Low + 5 High', None, 5, 5),
]

results = []
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

scenario_colors = ['#2E86AB', '#A23B72', '#F18F01']

for idx, (title, subset_df, n_low, n_high) in enumerate(scenarios):
    ax = axes[idx]

    np.random.seed(42)
    if subset_df is not None:
        sample_indices = np.random.choice(len(subset_df), size=10, replace=False)
        train_data = subset_df.iloc[sample_indices]
    else:
        low_indices = np.random.choice(len(low_thp), size=n_low, replace=False)
        high_indices = np.random.choice(len(high_thp), size=n_high, replace=False)
        train_data = pd.concat([low_thp.iloc[low_indices], high_thp.iloc[high_indices]], ignore_index=True)

    test_data = data_clean.drop(train_data.index).reset_index(drop=True)

    X_train = train_data[covariate_cols].values
    y_train = train_data['THP'].values
    X_test = test_data[covariate_cols].values
    y_test = test_data['THP'].values

    model = TabPFNRegressor(n_estimators=4, model_path=model_path, device='cuda')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append({
        'Scenario': title,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    })

    ax.scatter(y_test, y_pred, alpha=0.5, s=15, c=scenario_colors[idx], edgecolors='none')
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, alpha=0.7)

    ax.set_xlim(min_val - 0.5, max_val + 0.5)
    ax.set_ylim(min_val - 0.5, max_val + 0.5)
    ax.set_aspect('equal', adjustable='box')

    ax.text(0.95, 0.05, f'RMSE={rmse:.3f}\nMAE={mae:.3f}\nR²={r2:.3f}',
            transform=ax.transAxes, fontsize=9, va='bottom', ha='right',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='gray', boxstyle='round,pad=0.3'))

    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('Actual THP', fontsize=10)
    if idx == 0:
        ax.set_ylabel('Predicted THP', fontsize=10)
    ax.tick_params(axis='both', labelsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
fig_path = os.path.join(output_dir, 'x2_tabpfn_sampling_comparison.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

results_df = pd.DataFrame(results)
csv_path = os.path.join(output_dir, 'x2_sampling_results.csv')
results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

print("\n" + "=" * 60)
print("TabPFN Sampling Strategy Comparison:")
print("=" * 60)
print(results_df.to_string(index=False))
print("=" * 60)
print(f"\nPlot saved to: {fig_path}")
print(f"Results saved to: {csv_path}")