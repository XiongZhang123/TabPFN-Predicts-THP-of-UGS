"""
DATA.csv 数据初步分析
展示19口井样本数 + 变量分布特征
"""

import os
import sys

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_dir)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.gridspec as gridspec

rcParams['font.family'] = 'Times New Roman'
rcParams['axes.unicode_minus'] = False

df = pd.read_csv(os.path.join(project_dir, 'DATA.csv'))
wells = sorted(df['well_id'].unique().tolist(), key=lambda x: int(x.replace('X', '')))

output_dir = os.path.dirname(os.path.abspath(__file__))
os.makedirs(output_dir, exist_ok=True)

colors_main = ['#E63946', '#F77F00', '#06A77D', '#118AB2', '#7209B7']
phase_colors = ['#2E86AB', '#A23B72']

units = {
    'Qg': r'Qg ($10^4\mathrm{m}^3$)',
    'Qw': r'Qw ($\mathrm{m}^3$)',
    'CHP': r'CHP (MPa)',
    'T': r'T (℃)',
    'THP': r'THP (MPa)',
    'Gnet': r'Gnet ($10^8\mathrm{m}^3$)',
}

boxplot_cols = ['Qg', 'Qw', 'CHP', 'T', 'THP']

fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(3, 3, hspace=0.45, wspace=0.35)

# (a) 样本数条形图
ax0 = fig.add_subplot(gs[0, 0])
well_counts = df.groupby('well_id').size().reindex(wells)
ax0.bar(range(len(wells)), well_counts.values, color='#118AB2', edgecolor='navy', linewidth=0.5, alpha=0.85)
ax0.set_xticks(range(len(wells)))
ax0.set_xticklabels(wells, rotation=45, ha='right', fontsize=8)
ax0.set_xlabel('Well', fontsize=11)
ax0.set_ylabel('Sample Count', fontsize=11)
ax0.set_title('(a) Sample Count per Well', fontsize=12, fontweight='bold')
ax0.grid(True, axis='y', linestyle='--', alpha=0.4)
for i, v in enumerate(well_counts.values):
    ax0.text(i, v + 30, str(v), ha='center', va='bottom', fontsize=6)

# (b) Phase分布堆叠条形图（每口井）
ax2 = fig.add_subplot(gs[0, 1])
phase_by_well = df.groupby(['well_id', 'Phase']).size().unstack(fill_value=0).reindex(wells)
bottom = np.zeros(len(wells))
for i, phase in enumerate(phase_by_well.columns):
    ax2.bar(range(len(wells)), phase_by_well[phase], bottom=bottom, color=phase_colors[i], label=f'Phase {phase}', alpha=0.85)
    bottom += phase_by_well[phase].values
ax2.set_xticks(range(len(wells)))
ax2.set_xticklabels(wells, rotation=45, ha='right', fontsize=8)
ax2.set_xlabel('Well', fontsize=10)
ax2.set_ylabel('Count', fontsize=10)
ax2.set_title('(b) Phase by Well', fontsize=12, fontweight='bold')
ax2.legend(fontsize=8, loc='upper right')
ax2.grid(True, axis='y', linestyle='--', alpha=0.4)

# (c) Gnet按日期排序的曲线图
ax3 = fig.add_subplot(gs[0, 2])
df_gnet = df[['Date', 'Gnet']].drop_duplicates(subset='Date').copy()
df_gnet['timestamp'] = pd.to_datetime(df_gnet['Date'], format='%Y.%m.%d')
df_gnet = df_gnet.sort_values('timestamp').reset_index(drop=True)
ax3.plot(df_gnet['timestamp'], df_gnet['Gnet'], color='#E63946', linewidth=1.5, alpha=0.85)
ax3.fill_between(df_gnet['timestamp'], df_gnet['Gnet'], alpha=0.15, color='#E63946')
ax3.set_xlabel('Date', fontsize=10)
ax3.set_ylabel(units['Gnet'], fontsize=10)
ax3.set_title('(c) Gnet over Time', fontsize=12, fontweight='bold')
ax3.grid(True, linestyle='--', alpha=0.4)
ax3.tick_params(axis='x', rotation=30, labelsize=8)

# (d-h) 五个数值变量的箱线图（按井分组）
for idx, col in enumerate(boxplot_cols):
    row = 1 + idx // 3
    col_pos = idx % 3
    ax = fig.add_subplot(gs[row, col_pos])

    data_by_well = [df[df['well_id'] == w][col].dropna().values for w in wells]
    bp = ax.boxplot(data_by_well, labels=wells, patch_artist=True, widths=0.6,
                    showfliers=True, flierprops={'marker': '.', 'markersize': 2, 'alpha': 0.3})
    for patch in bp['boxes']:
        patch.set_facecolor(colors_main[idx])
        patch.set_alpha(0.6)
    ax.set_xticklabels(wells, rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('Well', fontsize=10)
    ax.set_ylabel(units[col], fontsize=10)
    ax.set_title(f'({chr(100 + idx)}) {col} Distribution by Well', fontsize=11, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)

fig_path = os.path.join(output_dir, 'data_exploratory_analysis.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Plot saved to: {fig_path}")
