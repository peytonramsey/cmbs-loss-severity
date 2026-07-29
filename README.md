# CMBS Loss Severity Modeling

**Quantitative Research Assessment | Machine Learning Analyst Take-Home**

A two-part quantitative research assessment analyzing commercial mortgage-backed securities (CMBS) loan loss severity using a real-world dataset of ~40,000 loans. The work covers exploratory data analysis, financial interpretation, regression modeling, model diagnosis, and an experimental XGBoost implementation.

---

## Problem Background

When a borrower defaults on a commercial real estate loan, the lender repossesses and sells the property. If the sale price falls below the outstanding loan balance, the difference is called **severity**. For example, a borrower owing $200M on a property that sells for $150M produces $50M in severity (25%).

Severity is a critical risk metric in CMBS trading because losses on underlying loans translate directly to losses on the corresponding bonds. The goal of this assessment was to:

1. Evaluate whether office properties show higher loss severity than other property types (consistent with the post-pandemic remote work hypothesis).
2. Build a predictive model for severity and diagnose its limitations.

---

## Dataset

Three CSV files provided:

**`property_data.csv`** - Property-level attributes
| Column | Description |
|---|---|
| `propname` | Property identifier |
| `cssaproptype` | Shorthand property type code |
| `proptype` | Longhand property type |
| `proptypelong` | Detailed property type |
| `state` | US state |
| `msa_category` | Metropolitan statistical area grouping |
| `year_built` | Year building was constructed |
| `sqft` | Building size in square feet |

**`loan_data.csv`** - Loan and property financial attributes
| Column | Description |
|---|---|
| `loan_id` | Loan identifier |
| `propname` | Property identifier (join key) |
| `orig_date` / `end_date` | Loan origination and end dates |
| `loan_size_mm` | Loan size in millions of dollars |
| `occ_at_orig` / `occ` | Occupancy rate at origination vs. current |
| `ltv` | Loan-to-value ratio |
| `noi_at_orig` / `noi` | Net operating income at origination vs. current |
| `is_30d` / `is_90d` | Delinquency flags (30-day, 90-day) |
| `severity` | Loss severity as a decimal (0 to 1) — target variable |

**`predictions.csv`** - 1,000 out-of-sample loans with blank severity column for model application.

---

## Part 1: Office Distress Analysis

### Task

The portfolio manager's hypothesis: office properties have higher loss severity than other commercial property types due to reduced demand from remote and hybrid work.

Properties were categorized into three groups using `cssaproptype` and `proptypelong`:
- **Office**: single-purpose office buildings
- **Mixed-Use with Office**: properties with office as one component (e.g., office plus retail)
- **Non-Office**: all other commercial properties (warehouses, hotels, apartments, malls)

### Findings

| Property Type | Avg. Severity | Sample Size |
|---|---|---|
| Office | 10.1% | 6,880 |
| Mixed-Use with Office | 7.75% | 920 |
| Non-Office | 5.8% | 31,791 |

The hypothesis is supported. Office properties show the highest average severity at 10.1%, roughly 74% higher than non-office properties at 5.8%. Mixed-use properties with office components fall in between at 7.75%, about 23% lower than pure office, which is consistent with secondary income streams (retail, residential) partially cushioning the impact of office vacancy.

### Economic Explanation

Reduced office demand from hybrid and remote work leads to lower occupancy and therefore lower net operating income. Lower NOI reduces the property's market value, which widens the gap between outstanding loan balance and sale price — which is precisely what severity measures. Mixed-use properties partially offset this through diversified income streams. Non-office properties (residential, industrial, warehouse) have generally more stable demand drivers, though the category is heterogeneous enough that its low average masks variation across subtypes.

**Methodological note:** Averages are computed at the loan level, which slightly overweights properties with multiple loans. The wide confidence interval on mixed-use properties reflects the small sample size (n=920) rather than materially higher variance in underlying severity.

---

## Part 2: Modeling Loss Severity

### Feature Engineering

**Raw features selected:**
- `ltv`: Loan-to-value ratio. Higher LTV means less equity cushion if property value drops, directly increasing loss exposure.
- `occ`: Current occupancy. Occupancy drives rental income, which services the debt.
- `noi`: Current net operating income. Deteriorated NOI signals a property less able to support its debt obligations.
- `cssaproptype`: Property type. Captures structural differences in demand stability across asset classes.
- `year_built`: Building age. Older buildings are less competitive for new tenants and more costly to maintain.

**Engineered features:**
- `occ_change`: `occ - occ_at_orig`. Captures occupancy deterioration over the loan's life.
- `noi_change_pct`: Percent change in NOI from origination. Captures income deterioration relative to underwriting assumptions.
- `is_office_flag` / `is_mixed_office_flag`: Binary indicators from the Part 1 classification logic.
- `loan_age_days`: `end_date - orig_date`. Time elapsed since origination as a proxy for loan seasoning.

### Linear Regression Results

| Metric | Value |
|---|---|
| R-squared | 0.135 |
| Mean Squared Error | High (predictions clustered near the mean) |

The scatter plot confirmed the model's failure mode: true severity values are heavily skewed toward 0 with a long right tail, while the model predicts near the mean for most observations. R-squared of 13.5% indicates the linear model explains very little of the variation in severity.

### Why Linear Regression Fails

Three structural problems explain the poor performance:

1. **Severity is zero-inflated and bounded.** The distribution clusters at 0 with occasional large spikes. Linear regression is not built for this pattern and produces predictions outside the valid [0, 1] range.
2. **Non-linear interactions.** Features like low occupancy combined with high LTV likely interact multiplicatively to drive severity, but OLS only models independent additive effects.
3. **Model misspecification.** A linear relationship between features and severity is not the correct functional form for a bounded, skewed target.

### Proposed Alternative: XGBoost

XGBoost addresses all three failure modes. Tree-based splits naturally capture non-linear thresholds and feature interactions without manual specification. Predictions aggregate over leaf values fit to the training target, keeping outputs much closer to the valid severity range. Interpretability is preserved through feature importance scores in place of regression coefficients.

### Experimental Results

XGBoost was implemented using the same feature set plus `loan_size_mm`, `noi_at_orig`, `occ_at_orig`, and `msa_category`, which showed non-linear or threshold relationships with severity that linear correlation missed.

| Model | R-squared |
|---|---|
| Linear Regression (baseline) | 0.135 |
| XGBoost (primary features) | 0.282 |
| XGBoost + delinquency flags (robustness check) | ~0.55 |

The delinquency flags (`is_30d`, `is_90d`) were deliberately excluded from the primary model. Including them raised R-squared to ~0.55, but these flags are symptomatic of distress already underway rather than leading indicators. A model that tracks delinquency status is not revealing which property or loan characteristics drive loss severity — it is just re-encoding information that would only be available once a loan is already in trouble. The primary XGBoost model is the more useful and honest result.

The trained model was applied to the out-of-sample `predictions.csv` data to generate severity predictions.

---

## Key Takeaways

- **Office distress is real and measurable in the loan data.** The severity premium for office properties (10.1% vs. 5.8% for non-office) is economically consistent with remote work headwinds and not a sample artifact.
- **Severity is a hard modeling target.** Its zero-inflated, bounded distribution violates the assumptions of linear regression in multiple ways simultaneously. Recognizing why a model fails is as important as building a better one.
- **Feature engineering with economic intuition matters.** Change-based features (`occ_change`, `noi_change_pct`) outperform raw snapshot features because they capture deterioration relative to underwriting assumptions rather than absolute levels.
- **Leaky features inflate performance metrics.** Delinquency flags are the most obvious example: they improve R-squared dramatically but make the model operationally useless as a forward-looking risk tool.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Modeling | scikit-learn (LinearRegression), XGBoost |
| Data Processing | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| Environment | Jupyter Notebook |

---

## Files

- `part1.ipynb` — EDA, property classification, severity comparison, confidence interval plot
- `part1.txt` — Written responses to Part 1 questions
- `part2.ipynb` — Feature engineering, linear regression, XGBoost implementation, out-of-sample predictions
- `part2.txt` — Written responses to Part 2 questions
