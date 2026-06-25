"""
X2井 THP TabPFN SHAP依赖图
T, CHP, Qg三个特征，用Phase着色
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
print(f"Loaded: shap_values={shap_values.shape}, X_test={X_test_sample.shape}")

feature_indices = {name: i for i, name in enumerate(covariate_cols)}
phase_values = X_test_sample[:, feature_indices['Phase']]

target_features = ['T', 'CHP', 'Qg']
phase_colors = {0: '#2E86AB', 1: '#A23B72'}
phase_labels = {0: 'Phase 0', 1: 'Phase 1'}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, feature_name in enumerate(target_features):
    ax = axes[idx]
    feat_idx = feature_indices[feature_name]
    feat_values = X_test_sample[:, feat_idx]
    shap_vals = shap_values[:, feat_idx]

    for phase_val in [0, 1]:
        mask = phase_values == phase_val
        ax.scatter(
            feat_values[mask],
            shap_vals[mask],
            c=phase_colors[phase_val],
            label=phase_labels[phase_val],
            alpha=0.6,
            s=20,
            edgecolors='none'
        )

    ax.set_xlabel(feature_name, fontsize=12)
    ax.set_ylabel(f'SHAP value for {feature_name}', fontsize=11)
    ax.set_title(f'({chr(97 + idx)}) {feature_name} Dependence', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

plt.tight_layout()
fig_path = os.path.join(output_dir, 'x2_shap_dependence_plot.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nPlot saved to: {fig_path}")
