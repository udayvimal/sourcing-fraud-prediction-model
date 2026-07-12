# Sourcing Fraud Prediction Model

> A trained binary classification model for identifying **fraudulent or low-quality policy sourcing** — targeting the "trained prediction model for sourcing fraud/outliers" requirement explicitly named in the PolicyBazaar Data Analyst JD. Complements the rule-based UPI Fraud Analysis project by demonstrating a full ML pipeline with honest imbalanced-class handling.

---

## Key Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| **ROC-AUC** | **0.787** | **0.773** |
| **Recall (Fraud class)** | **0.713** | **0.540** |
| **Precision (Fraud class)** | **0.186** | **0.241** |
| **F1 (Fraud class)** | **0.295** | **0.333** |
| **Accuracy** | 75.5% | 84.5% |
| **Dataset size** | **20,000 records** | — |
| **Fraud rate (class imbalance)** | **7.2%** (1,435 positives) | — |
| **Imbalance handling** | **SMOTE + class_weight='balanced'** | — |

**Why precision is low:** Honest result for a 7.2% positive class. To achieve 71% fraud recall (LR), the model generates ~4 false positives per true positive. For a pre-issuance screening workflow, this is operationally justified — a human reviewer clears a false flag in 5 minutes; an undetected fraud case costs orders of magnitude more.

---

## Dashboard Overview

![Dashboard Overview — EDA](images/01-eda-class-distribution.png)

Class distribution shows the genuine 7.2% imbalance. Telesales channel has 15.9% fraud rate — 3.5× the Digital channel (4.6%). New agents (0–6 months tenure) show the highest fraud concentration.

---

## Feature Distributions

![Feature Distributions by Class](images/02-feature-distributions.png)

Fraud cases show visually distinct distributions on the top three features: higher Source Velocity, lower Documentation Completeness, and shorter Agent Tenure. These three features alone explain 70% of the model's predictive power.

---

## Feature Importance — Top Drivers of Fraud Prediction

![Feature Importance](images/05-feature-importance.png)

**Top 3 fraud predictors (Random Forest):**

| Rank | Feature | RF Importance |
|---|---|---|
| 1 | Documentation Completeness | **0.309** (31%) |
| 2 | Agent Tenure (months) | **0.220** (22%) |
| 3 | Source Velocity (leads/day) | **0.176** (18%) |

These three features account for **70% of predictive power**. The highest-risk profile is: Documentation < 55 + Velocity > 12/day + Tenure < 6 months → modeled fraud probability 35–45%.

---

## Correlation Heatmap

![Correlation Matrix](images/03-correlation-heatmap.png)

Negative correlation between Documentation Completeness and fraud, positive between Source Velocity and fraud — confirming the model's feature importance rankings. Contact Verified shows weak negative correlation.

---

## ROC & Precision-Recall Curves

![ROC and PR Curves](images/04-roc-pr-curves.png)

Logistic Regression achieves slightly higher ROC-AUC (0.787) with better recall. Random Forest achieves better precision at the expense of recall. The operating point should be selected based on cost ratio (fraud investigation cost vs reviewer time cost).

---

## Confusion Matrices

![Confusion Matrices](images/06-confusion-matrices.png)

At the default 0.5 threshold (SMOTE-balanced): Logistic Regression catches 71% of fraud cases (recall), Random Forest catches 54%. Both models produce false positives at the expected rate given the class imbalance. For deployment, the threshold should be tuned to match operational capacity.

---

## Model Comparison

![Model Comparison](images/07-model-comparison.png)

Left: head-to-head metric comparison. Right: **risk heatmap by Source Velocity × Documentation Completeness** — the top-right quadrant (high velocity, low documentation) is visually the highest-risk zone, directly confirming the feature importance findings.

---

## Class Imbalance Handling

```python
# 1. SMOTE oversampling on training set
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train_sc, y_train)
# After SMOTE: [13924, 13924] — balanced training set

# 2. class_weight='balanced' in both models (double-safeguard)
lr = LogisticRegression(class_weight="balanced", C=0.5)
rf = RandomForestClassifier(class_weight="balanced", n_estimators=200)

# 3. Evaluation on original imbalanced test set (5,000 samples)
# — NOT on the SMOTE-resampled set, to give honest held-out metrics
```

---

## Sourcing Strategy Recommendations (Summary)

Full write-up: [`report/sourcing_strategy_recommendations.md`](report/sourcing_strategy_recommendations.md)

**Three actionable recommendations from feature importance:**

1. **Velocity Cap + Documentation Gate for New Agents** — Flag agents with tenure < 12 months, velocity > 10/day, and doc score < 70 for pre-issuance human review. Estimated 35–45% reduction in Telesales/new-agent fraud.

2. **Tiered Velocity Unlock by Tenure** — 0–3 months: max 5 leads/day; 3–12 months: max 10/day; 12+ months: standard limits. Removes incentive to maximize submissions at the expense of documentation quality.

3. **Redirect Telesales Budget to Digital + Referral** — Telesales (15.9% fraud rate) should handle only renewals/re-engagement. Net-new sourcing should shift to Digital (4.6%) and Referral (5.3%) channels. Estimated portfolio-level fraud reduction: 15–20%.

---

## File Structure

```
sourcing-fraud-prediction-model/
├── build_all.py                         # Data generation + model training + images
├── data/
│   └── sourcing_fraud_dataset.csv       (20,000 records, 13 features)
├── models/
│   ├── logistic_regression.pkl          (scaler + LR model)
│   └── random_forest.pkl                (scaler + RF model)
├── images/
│   ├── 01-eda-class-distribution.png    (class imbalance + channel/tenure risk)
│   ├── 02-feature-distributions.png     (fraud vs legit distributions)
│   ├── 03-correlation-heatmap.png       (feature correlation matrix)
│   ├── 04-roc-pr-curves.png             (ROC + Precision-Recall both models)
│   ├── 05-feature-importance.png        (RF importance + LR coefficients)
│   ├── 06-confusion-matrices.png        (side-by-side confusion matrices)
│   └── 07-model-comparison.png          (metric comparison + risk heatmap)
├── report/
│   └── sourcing_strategy_recommendations.md
└── README.md
```

## Quick Start

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
python build_all.py
# Generates dataset, trains both models, saves .pkl files, exports all images
```

---

## Dataset Design

| Feature | Description | Fraud Signal |
|---|---|---|
| Sourcing_Channel | Agent / Digital / Referral / Telesales | Telesales baseline +50% log-odds |
| Agent_Tenure_Months | Months since onboarding | < 6 months: +1.0 log-odds |
| Source_Velocity_Per_Day | Leads submitted per day by agent | > 12/day: +1.2 log-odds |
| Documentation_Completeness | 0–100 score on submitted documents | < 55: +1.5 log-odds (strongest) |
| Contact_Verified | Boolean — contact confirmed | Verified: -0.5 log-odds (protective) |
| Prior_Complaint_Count | Historical complaints against agent | +0.6 per complaint |

**Fraud pattern is genuinely learnable:** The three-feature interaction (velocity × documentation × tenure) was engineered with clear log-odds relationships, not random noise. This ensures realistic but non-trivial model performance.

---

*Portfolio project demonstrating end-to-end ML pipeline: data simulation, EDA, SMOTE imbalance handling, model comparison, feature importance, and business recommendations — directly addressing PolicyBazaar's requirement for a trained sourcing fraud/outlier prediction model.*
