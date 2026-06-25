"""
X2井 THP TabPFN SHAP值计算脚本
训练模型并计算SHAP值，保存结果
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
from sklearn.model_selection import train_test_split

weights_dir = os.path.join(script_dir, 'tabpfn-weights')
model_path = os.path.join(weights_dir, 'tabpfn-v3-regressor-v3_default.ckpt')
from tabpfn import TabPFNRegressor

output_dir = os.path.join(script_dir, 'shap_analysis')
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(os.path.join(script_dir, 'DATA.csv'))
covariate_cols = ['Qg', 'Qw', 'CHP', 'T', 'Gnet', 'Phase']

df_x2 = df[df['well_id'] == 'X2'].copy()
df_x2['timestamp'] = pd.to_datetime(df_x2['Date'], format='%Y.%m.%d')
df_x2 = df_x2.sort_values('timestamp').reset_index(drop=True)

data_clean = df_x2[covariate_cols + ['THP']].dropna().reset_index(drop=True)

np.random.seed(42)
train_data, test_data = train_test_split(data_clean, test_size=0.2, random_state=42)

X_train = train_data[covariate_cols].values
y_train = train_data['THP'].values
X_test = test_data[covariate_cols].values
y_test = test_data['THP'].values

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

print("Training TabPFN model...")
model = TabPFNRegressor(
    n_estimators=4,
    model_path=model_path,
    device='cuda',
)
model.fit(X_train, y_train)
print("TabPFN model trained.")

X_test_sample = X_test[:200]
y_test_sample = y_test[:200]
print(f"Using {len(X_test_sample)} samples for SHAP analysis")

import shap

print("Computing SHAP values with KernelExplainer...")
background = shap.kmeans(X_train, 50)
explainer = shap.KernelExplainer(model.predict, background)

print("This may take a few minutes...")
shap_values = explainer.shap_values(X_test_sample, nsamples=50)
print(f"SHAP values computed: {shap_values.shape}")

shap_mean_abs = np.abs(shap_values).mean(axis=0)
importance_df = pd.DataFrame({
    'feature': covariate_cols,
    'importance': shap_mean_abs
}).sort_values('importance', ascending=False)

np.savez(
    os.path.join(output_dir, 'shap_values.npz'),
    shap_values=shap_values,
    X_test=X_test_sample,
    y_test=y_test_sample
)
importance_df.to_csv(os.path.join(output_dir, 'shap_importance.csv'), index=False)

print("\n" + "=" * 60)
print("Feature Importance Ranking:")
print("=" * 60)
for _, row in importance_df.iterrows():
    print(f"{row['feature']:12s}: {row['importance']:.4f}")
print("=" * 60)
print(f"\nSHAP values saved to: {output_dir}/shap_values.npz")
print(f"Importance CSV saved to: {output_dir}/shap_importance.csv")
