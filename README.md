# CMBS Loan Loss Severity: Office Distress and Severity Modeling

**Do office loans lose more when they default, and can loss severity be predicted from loan and property data?** An analysis of ~39,600 commercial mortgage-backed security (CMBS) loans.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![CI](https://github.com/peytonramsey/cmbs-loss-severity/actions/workflows/ci.yml/badge.svg)

---

## Problem

When a borrower defaults on a commercial real estate loan, the lender repossesses and sells the property. If the sale price falls below the outstanding loan balance, the shortfall is the loss **severity**. A borrower owing $200M on a property that sells for $150M produces $50M of severity (25%).

Severity matters to anyone holding or trading CMBS: losses on the underlying loans flow straight through to losses on the bonds. This project asks two questions:

1. **Are office properties more distressed?** Post-pandemic remote and hybrid work cut office demand. Does that show up as higher loss severity than other property types?
2. **Can severity be modeled?** Which loan and property characteristics predict it, and why does a simple model fail?

## Key results

![Mean loss severity by property group: Office 10.13%, Mixed-Use with Office 7.75%, Non-Office 5.79%, with 95% confidence intervals](reports/figures/severity_by_group.png)

| | Finding |
|---|---|
| **Office distress** | Office loans average **10.13%** severity against **5.79%** for non-office loans, **1.75x as much**. Mixed-use properties with office space sit in between at **7.75%**. |
| **Zero-inflated target** | **84.2%** of loans have zero severity. The rest spread across the full 0-100% range. |
| **Model performance** | XGBoost roughly doubles explained variance over linear regression: **R² 0.282 vs 0.135** on a held-out 20% test set. |
| **Leakage guard** | Adding delinquency flags lifts R² to **0.554**, but those flags only exist once a loan is already in trouble, so the primary model leaves them out. |

## Data

| File | Rows | Contents |
|---|---|---|
| `data/raw/loan_data.csv` | 39,699 | Loan terms and performance: size, LTV, occupancy and NOI at origination and now, delinquency flags, **severity** (target) |
| `data/raw/property_data.csv` | 37,858 | Property attributes: type codes, state, MSA group, year built, square footage |
| `data/raw/predictions.csv` | 1,000 | Out-of-sample loans with no severity, scored by the final model |

Loans join to properties on `propname`; one property can back several loans. After removing 108 rows with severity outside [0, 1], **39,591 loans** remain.

<details>
<summary>Schema</summary>

**property_data.csv**

| Column | Description |
|---|---|
| `propname` | Property identifier (join key) |
| `cssaproptype` | Shorthand property type code (`OF` office, `RT` retail, `MF` multifamily, `MU` mixed use, ...) |
| `proptype` / `proptypelong` | Longhand and detailed property type |
| `state` | US state |
| `msa_category` | Metropolitan statistical area grouping |
| `year_built` | Year the building was constructed |
| `sqft` | Building size in square feet |

**loan_data.csv**

| Column | Description |
|---|---|
| `loan_id` | Loan identifier |
| `propname` | Property identifier (join key) |
| `orig_date` / `end_date` | Loan origination and end dates |
| `loan_size_mm` | Loan size, $ millions |
| `ltv` | Loan-to-value ratio |
| `occ_at_orig` / `occ` | Occupancy at origination vs. current |
| `noi_at_orig` / `noi` | Net operating income at origination vs. current |
| `is_30d` / `is_90d` | 30- and 90-day delinquency flags |
| `severity` | Loss severity, 0 to 1 (target) |

</details>

**Limitations.** The dataset is **synthetic**. It does not describe real loans or properties. Findings show the method and the shape of the problem, not a market forecast. It contains no personal information.

## Approach

```mermaid
flowchart LR
    A[loan_data.csv] --> C[Left join on propname]
    B[property_data.csv] --> C
    C --> D[Drop severity outside 0-1]
    D --> E[Group: Office / Mixed-Use w/ Office / Non-Office]
    E --> F[01: Compare mean severity by group]
    E --> G[Feature engineering<br/>occ_change, noi_change_pct, loan_age_days]
    G --> H[02: Linear regression baseline]
    G --> I[02: XGBoost]
    I --> J[Robustness check: + delinquency flags]
    I --> K[Score predictions.csv]
```

1. **Classify property types.** Office uses the `OF` code. Mixed-use needs both `MU` *and* "office" in the detailed description; otherwise mixed-use properties with no office component would be counted. Everything else is non-office.
2. **Compare severity by group**, with 95% confidence intervals.
3. **Engineer change-based features.** `occ_change` and `noi_change_pct` capture deterioration relative to underwriting assumptions, and `loan_age_days` captures seasoning.
4. **Fit a linear regression baseline**, diagnose why it fails, then **fit XGBoost** on the same split.
5. **Check for leakage.** Re-fit with delinquency flags to see how much signal they carry, and keep them out of the primary model.

## Results and analysis

### 1. Office loans carry the highest severity

| Property group | Mean severity | Loans |
|---|---|---|
| Office | 10.13% | 6,880 |
| Mixed-Use w/ Office | 7.75% | 920 |
| Non-Office | 5.79% | 31,791 |

Reduced office demand lowers occupancy and NOI, which lowers property value and widens the gap between the loan balance and the sale price. Mixed-use properties partly offset this with retail or residential income. Mixed-use has the widest interval because its sample is small (n = 920), not because its severity is more variable.

![Mean severity by detailed property type, office highest at 10.1%, followed by lodging 8.5% and retail 7.4%](reports/figures/severity_by_property_type.png)

Breaking "non-office" apart shows why it shouldn't be read as one class. Lodging (8.5%) and retail (7.4%) are close to office, while self storage (1.4%) and cooperative housing (0.0%) pull the average down.

![Mean severity by decade built, peaking at 8.0% for 1980s buildings](reports/figures/severity_by_vintage.png)

Severity rises with building vintage up to the 1980s (8.0%), then falls. The pattern is not monotonic in age, so `year_built` enters the models as a raw number and the trees can pick up the hump.

### 2. Severity is a hard target

![Histogram of non-zero severities: 84.2% of loans have zero severity; the remaining 6,272 spread from near 0 to 100% with a mode around 40-55%](reports/figures/severity_distribution.png)

Most loans lose nothing, and the loans that do lose spread across the whole range. That shape breaks linear regression in three ways:

1. **Zero-inflated and bounded.** OLS predicts near the mean for most loans and can go outside [0, 1].
2. **Interactions.** Low occupancy combined with high LTV may matter more than either alone; OLS models each effect separately.
3. **Misspecification.** A straight line is the wrong functional form for a bounded, skewed target.

### 3. Model comparison

All models use an 80/20 train/test split (`random_state = 42`).

| Model | Features | Test R² | Test MSE |
|---|---|---|---|
| Linear regression | `ltv`, `occ`, `year_built`, `occ_change`, `noi_change_pct`, `loan_age_days`, office and mixed-use flags | 0.135 | 0.0296 |
| **XGBoost (primary)** | Above + `loan_size_mm`, `noi_at_orig`, `occ_at_orig`, `msa_category` | **0.282** | **0.0246** |
| XGBoost + delinquency flags | Above + `is_30d`, `is_90d` | 0.554 | not computed |

XGBoost settings: 200 trees, max depth 4, learning rate 0.05.

| Linear regression | XGBoost |
|---|---|
| ![Linear regression predicted vs true severity: predictions cluster near the mean regardless of true severity](reports/figures/notebook/nb02_linear_regression_pred_vs_true.png) | ![XGBoost predicted vs true severity: wider spread of predictions, but many zero-severity loans still predicted between 0.1 and 0.6](reports/figures/notebook/nb02_xgboost_pred_vs_true.png) |

*These two charts are the original notebook outputs, so they use matplotlib's default styling.*

## Evaluation and error analysis

- **Baseline.** R² is measured against always predicting the test-set mean (R² = 0), so the linear model explains 13.5% of the variance beyond that and XGBoost 28.2%.
- **Where XGBoost fails.** The vertical band at true severity = 0 in the scatter shows many zero-loss loans predicted at 0.1-0.6. The model can't separate loans that will lose nothing from loans that will lose something. Large losses (true severity above 0.6) are mostly under-predicted.
- **Out-of-range predictions.** A few XGBoost predictions fall slightly below 0, because boosting sums corrections without a bound.
- **Why the delinquency model is excluded.** Delinquency flags describe distress that is already under way. A model that leans on them only re-encodes information available once a loan is in trouble, which makes it useless as an early-warning tool.

**Limitations**

- Synthetic data.
- One train/test split, with no cross-validation and no confidence interval on R².
- XGBoost hyperparameters were set by hand, not tuned.
- Severity is averaged per loan, which slightly overweights properties with several loans.
- The by-type and by-vintage charts are descriptive; they don't control for other factors.

## How to run

Requires Python 3.10+.

```bash
git clone https://github.com/peytonramsey/cmbs-loss-severity.git
cd cmbs-loss-severity
python -m venv .venv && source .venv/bin/activate
make install        # pip install -r requirements-dev.txt && pip install -e .
make test           # 10 unit tests, < 1 second
make figures        # rebuilds every PNG in reports/figures/
jupyter lab notebooks/
```

Expected output of `make figures`:

```
Wrote descriptive figures to reports/figures/
01-office-distress.ipynb image 0 -> reports/figures/notebook/nb01_severity_by_group.png
02-severity-modeling.ipynb image 0 -> reports/figures/notebook/nb02_linear_regression_pred_vs_true.png
02-severity-modeling.ipynb image 1 -> reports/figures/notebook/nb02_xgboost_pred_vs_true.png
```

The model results come from the saved outputs of `notebooks/02-severity-modeling.ipynb`. Re-running that notebook refits the models; exact R² values may shift slightly with different XGBoost and scikit-learn versions.

## Repository structure

```
cmbs-loss-severity/
├── data/raw/                      # synthetic loan, property and scoring CSVs
├── notebooks/
│   ├── 01-office-distress.ipynb   # property grouping and severity comparison
│   └── 02-severity-modeling.ipynb # linear regression, XGBoost, scoring
├── src/cmbs_severity/
│   ├── data.py                    # load, join, filter, property grouping
│   ├── features.py                # engineered features and feature lists
│   └── plotting.py                # shared chart style
├── scripts/
│   ├── make_figures.py            # descriptive figures from the raw data
│   └── export_notebook_figures.py # saves notebook chart outputs as PNGs
├── reports/figures/               # every chart in this README
├── tests/                         # grouping, feature math, leakage guard
├── Makefile                       # install / test / lint / figures
├── pyproject.toml                 # package, ruff and pytest config
└── .github/workflows/ci.yml       # lint + tests on every push
```

## Future work

- **Two-stage (hurdle) model.** Classify *whether* a loan loses money, then regress *how much* given a loss. This targets the zero-inflation directly, which is the main failure mode above.
- **Cross-validation and tuning.** Replace the single split with k-fold CV, report R² with a spread, and tune XGBoost.
- **Feature attribution.** SHAP values to show which features drive predicted severity and whether the change-based features carry the signal the economics suggest.
- **Property-level weighting.** Aggregate to the property level, or weight loans, so multi-loan properties don't dominate the averages.

## Lessons learned

- **Understand the target before choosing a model.** The zero-inflated shape of severity explains most of the linear model's failure, and it was visible in a histogram before any model was fit.
- **A higher score can be the wrong answer.** The delinquency-flag model nearly doubled R², and it is the one model here that shouldn't be used.
- **Category definitions matter.** Pulling mixed-use properties by type code alone would have mixed office and non-office buildings; the detailed description field was needed to get the groups right.

## Author

**Peyton Ramsey** · [GitHub](https://github.com/peytonramsey)
