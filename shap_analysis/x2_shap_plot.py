"""
X2井 THP TabPFN SHAP可视化脚本
加载保存的SHAP值，绘制条形图和蜂群图
"""

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import shap

output_dir = os.path.join(script_dir, 'shap_analysis')

rcParams['font.family'] = 'Times New Roman'
rcParams['axes.unicode_minus'] = False

covariate_cols = ['Qg', 'Qw', 'CHP', 'T', 'Gnet', 'Phase']

print("Loading SHAP values...")
data = np.load(os.path.join(output_dir, 'shap_values.npz'))
shap_values = data['shap_values']
X_test_sample = data['X_test']
y_test_sample = data['y_test']
print(f"Loaded: shap_values={shap_values.shape}, X_test={X_test_sample.shape}")

importance_df = pd.read_csv(os.path.join(output_dir, 'shap_importance.csv'))
importance_df = importance_df.sort_values('importance', ascending=True)

print("\nFeature Importance:")
for _, row in importance_df.iterrows():
    print(f"{row['feature']:12s}: {row['importance']:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(covariate_cols)))
axes[0].barh(importance_df['feature'], importance_df['importance'], color=colors[::-1], edgecolor='navy', linewidth=0.5)
axes[0].set_xlabel('Mean |SHAP Value|', fontsize=12)
axes[0].set_ylabel('Feature', fontsize=12)
axes[0].set_title('(a) Feature Importance (Bar Chart)', fontsize=12, fontweight='bold')
axes[0].grid(True, axis='x', linestyle='--', alpha=0.5)
for i, (_, row) in enumerate(importance_df.iterrows()):
    axes[0].text(row['importance'] + 0.01, i, f'{row["importance"]:.3f}', va='center', fontsize=9)

plt.sca(axes[1])
shap.summary_plot(
    shap_values,
    X_test_sample,
    feature_names=covariate_cols,
    show=False,
    plot_size=None,
)
axes[1].set_title('(b) SHAP Beeswarm Plot', fontsize=12, fontweight='bold', pad=10)
axes[1].set_xlabel('SHAP Value (impact on THP prediction)', fontsize=11)
axes[1].set_ylabel('Features', fontsize=11)

plt.tight_layout()
fig_path = os.path.join(output_dir, 'x2_tabpfn_shap_analysis.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nPlot saved to: {fig_path}")
