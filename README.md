# Wellhead Tubing Pressure Prediction for Bottom-Water Gas Reservoir Underground Gas Storage Using TabPFN with Interpretability Analysis

This project uses **TabPFN V3** to predict wellhead tubing pressure (THP) for bottom-water gas reservoir underground gas storage (UGS), comparing it with XGBoost and Random Forest, and incorporating SHAP-based interpretability analysis.

## Dataset

- **Location**: A bottom-water gas reservoir underground gas storage in Eastern China
- **Wells**: 19 production wells (X1~X19)
- **Samples**: 22,575 total (440~2,710 samples per well)
- **Time Period**: March 2015 ~ June 2024

### Variable Description

| Variable | Description | Unit |
|----------|-------------|------|
| Qg | Gas production/injection rate (negative for injection, positive for production) | 10⁴ m³/d |
| Qw | Water production rate (zero during injection) | m³/d |
| CHP | Casing Pressure | MPa |
| T | Wellhead Temperature | ℃ |
| Gnet | Cumulative Net Gas Production | 10⁸ m³ |
| Phase | Binary Phase Indicator (0=Injection, 1=Production) | - |
| **THP** | **Wellhead Tubing Pressure (Target)** | **MPa** |

## Directory Structure

```
T-T/
├── DATA.csv                              # Raw dataset
├── data_analysis/                        # Exploratory Data Analysis
│   ├── data_exploratory_analysis.py      # Analysis script
│   └── data_exploratory_analysis.png     # Analysis figures
├── model_comparison_results/             # Full-Well 3-Fold Cross-Validation
│   ├── model_comparison.py               # Comparison script
│   ├── model_comparison_results.csv      # Evaluation metrics per well
│   └── model_comparison_chart.png        # Comparison bar charts
├── fewshot_comparison/                    # Few-Shot Comparison Experiment
│   ├── x2_fewshot_comparison.py           # Experiment script
│   ├── x2_fewshot_comparison_3x3.png       # 3×3 comparison figure
│   ├── x2_sampling_results.csv            # Results at different sample sizes
│   └── x2_tabpfn_sampling_comparison.png  # Sampling comparison figure
├── shap_analysis/                         # SHAP Interpretability Analysis
│   ├── x2_shap_compute.py                 # SHAP value computation script
│   ├── x2_shap_plot.py                    # SHAP visualization script
│   ├── x2_shap_dependence_plot.py         # Feature dependence plot script
│   ├── x2_sampling_comparison.py          # Few-shot SHAP comparison
│   ├── shap_values.npz                    # SHAP values data
│   ├── shap_importance.csv                 # Feature importance
│   ├── x2_tabpfn_shap_analysis.png        # SHAP Beeswarm plot
│   └── x2_shap_dependence_plot.png        # Feature dependence plot
└── tabpfn-weights/                        # TabPFN Model Weights
    ├── tabpfn-v3-regressor-v3_default.ckpt(You can find the download instructions in the README.md file under the tabpfn-weights directory.)
    └── config.json
```

## Model Comparison Results

Three-fold cross-validation averaged across 19 wells:

| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| **TabPFN V3** | **0.889** | **0.360** | **0.978** |
| RandomForest | 1.149 | 0.555 | 0.965 |
| XGBoost | 1.263 | 0.582 | 0.959 |

TabPFN outperforms traditional machine learning methods across all metrics, particularly showing significant advantages on "difficult wells" (e.g., X14, X9).

## Experimental Design

### Full-Well Cross-Validation
Three-fold cross-validation is performed on each of the 19 wells to evaluate model robustness across varying sample sizes and noise levels.

### Few-Shot Comparison
Well X2 is selected to test model performance under extreme data scarcity, using 500, 100, and 10 training samples respectively.

### SHAP Interpretability Analysis
KernelSHAP is employed to analyze the prediction logic of TabPFN on Well X2, revealing the contribution magnitude and direction of each feature to wellhead tubing pressure prediction.
