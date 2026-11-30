# Taiwan Real Estate Valuation (Interpretable OLS)

An interpretable Ordinary Least Squares (OLS) hedonic pricing model built for a Kaggle predictive modeling competition. Designed specifically for a small-sample dataset ($N = 331$), the pipeline uses domain-grounded econometric feature engineering and 10-fold cross-validation to outperform black-box ensemble baselines while maintaining strict statistical significance ($p < 0.01$) across all predictors.

**Proponent:** Zophie Ong  
**Final Score:** `15.19879` Public LB RMSE (Rank #12)  
**10-Fold CV RMSE:** `6.6471` (± `1.1243`)  

---

## Model Progression

Iterative improvements validated via 10-fold cross-validation and Kaggle public leaderboard submissions:

| Iteration | Key Econometric Change | Public LB RMSE |
| :--- | :--- | :---: |
| **1. Baseline OLS** | Raw linear features (`transaction_date`, `house_age`, `distance_to_mrt`, `convenience_stores`, `latitude`) | `16.24` |
| **2. Non-Linear Decay & Age Hinge** | Applied $\ln(\text{distance\_to\_mrt})$ winsorized to `[150, 2000]` m and added piecewise `house_age` hinge at 20 years | `15.40170` |
| **3. Spatial Plateau Capping** | Winsorized `latitude` to `[24.950, 24.980]` to model the northern price plateau in Sindian | `15.20104` |
| **4. Final Tuned OLS (Best)** | Refined thresholds via 10-Fold CV: `age_hinge` at 18 yrs, MRT `[125, 2000]` m, `latitude` `[24.950, 24.978]` | **`15.19879`** |

---

## Feature Engineering

All six predictors in `make_features()` are statistically significant at $p < 0.01$ (`max_p = 0.0056`):

| Feature | Transformation | Econometric Rationale |
| :--- | :--- | :--- |
| `transaction_date` | Raw continuous | Captures linear market appreciation across the transaction window. |
| `house_age` | Raw continuous | Captures rapid initial physical depreciation in newer buildings. |
| `age_hinge_18` | $\max(0, \text{age} - 18)$ | Piecewise linear spline; depreciation flattens after 18 years as land value dominates structure value. |
| `log_mrt_cap` | $\ln(\text{clip}(\text{mrt}, 125, 2000))$ | Models diminishing marginal utility of transit proximity while preventing extreme outliers from skewing slope estimates. |
| `convenience_stores` | Raw count | Linear amenity premium for nearby retail density. |
| `latitude` | $\text{clip}(\text{lat}, 24.950, 24.978)$ | Captures the south-to-north price gradient toward Taipei without extrapolating beyond Sindian's urban core. |

---

## Setup

Requires Python 3.10+.

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1
# Windows (cmd)
venv\Scripts\activate.bat
# macOS / Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook

```

> **Note on Data:** The competition dataset is private and excluded from this repository. To run the notebook locally outside Kaggle, place `train.csv` and `test.csv` (or the public [UCI Real Estate Valuation Data Set](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)) into a `data/` directory and update the file path in Cell 2.

---

## Project Structure

```
taiwan-real-estate-ols/
├── taiwan_real_estate_ols.ipynb   # Full pipeline: feature engineering, 10-fold CV, OLS diagnostics, export
├── requirements.txt
└── README.md

```

---

## Demo Video

[LINK](https://youtu.be/0oAo2X6p1TQ)
