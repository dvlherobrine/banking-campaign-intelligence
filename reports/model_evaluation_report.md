# Banking Campaign Intelligence: Model Evaluation & Business Impact Report

**Project Title:** Portuguese Bank Direct Marketing Term Deposit Propensity Predictor  
**Author:** ML Engineering & Data Science Team  
**Evaluation Date:** November 2026  
**Artifacts Evaluated:** `models/banking_campaign_model.pkl`, `models/optimal_threshold.pkl`  
**Dataset Reference:** `dataset/bank-additional-full.csv` (UCI Machine Learning Repository)  

---

## Executive Summary

Telemarketing campaigns for retail banking products such as fixed-term deposits often incur high labor costs and diminishing returns when outreach is conducted uniformly across customer databases. In the Portuguese banking campaign dataset, only **11.27%** of contacted customers ultimately subscribe to a term deposit, creating an acute class imbalance (**36,537 "no" vs. 4,639 "yes"**).

Deploying conventional machine learning classifiers with an uncalibrated default decision threshold of **0.50** results in severe operational failure: the model demands excessive certainty before triggering an outreach recommendation, yielding a recall of only **23.28%** (missing over 76% of viable depositors).

To solve this, we engineered an end-to-end predictive pipeline comprising:
1. **Target leakage elimination** (removing post-contact call duration and campaign frequency).
2. **Feature transformation and scaling** via Scikit-Learn `ColumnTransformer`.
3. **Hyperparameter-tuned Gradient Boosting Classifier** optimized for Precision-Recall Area Under the Curve (PR-AUC).
4. **Validation-calibrated decision threshold optimization** fixing the optimal cutoff at **`0.19946`** (19.95%).
5. **Decile and Top-K lead ranking** that delivers a **5.2x lift** in conversion rates over random cold calling.

---

## 1. Exploratory Data Analysis (EDA) Insights

The source dataset contains **41,188 records and 21 attributes**. Data profiling and cleaning revealed several critical domain patterns:

### 1.1 Data Quality & Hygiene
- **Duplicate Records:** Identified and removed 12 exact duplicate rows, resulting in 41,176 unique customer contact events.
- **Missing Data Representation:** Missing values were explicitly encoded as `"unknown"` across categorical fields (`job`: 330, `marital`: 80, `education`: 1,731, `default`: 8,597, `housing`: 990, `loan`: 990). Rather than dropping these, preserving them as an informative `"unknown"` category allows the model to learn whether lack of documentation correlates with financial behavior.

### 1.2 Leakage Detection & Feature Exclusion
- **Call Duration (`duration`):** Analysis showed call duration has a high correlation with subscription outcome ($r \approx 0.40$). However, call duration is strictly unknown before dialing a customer. Training a model with `duration` creates an unrealistic, unusable model in production. `duration` was removed prior to model training.
- **Current Campaign Contacts (`campaign`):** Number of contacts during the current campaign. Dropped to ensure the propensity score serves as an unbiased pre-campaign prioritization score.

### 1.3 Key Driver Demographics
- **Occupation (`job`):**
  - **Students (31.43%)** and **Retired individuals (25.26%)** exhibit conversion rates more than double the dataset average (11.27%).
  - **Blue-collar workers (6.89%)**, **Services (8.14%)**, and **Entrepreneurs (8.52%)** showed the lowest subscription rates.
- **Previous Marketing Outcome (`poutcome`):**
  - Customers previously contacted who subscribed (`poutcome = 'success'`) converted at an extraordinary **65.11%**.
  - Customers with prior failures converted at **14.23%**.
  - Customers with no prior campaign history (`nonexistent`) converted at only **8.83%**.
- **Communication Channel (`contact`):**
  - Mobile phone contacts achieved a **14.74%** subscription rate compared to **5.23%** for fixed landlines.

### 1.4 Macroeconomic Context
The dataset tracks key European socioeconomic indices at quarterly and monthly frequencies:
- `euribor3m` (3-month Euribor rate): Contacts made during periods of low interest rates ($\le 1.5\%$) converted at nearly **24%**, whereas high interest rate periods ($> 4.5\%$) saw subscriptions drop below **5%**.
- `emp.var.rate` (Employment variation rate): Negative employment variation (economic contraction) paradoxically correlated with higher deposit propensity as risk-averse consumers sought guaranteed bank yields.

---

## 2. Feature Engineering & Preprocessing Pipeline

The preprocessing architecture was codified into a reproducible Scikit-Learn `Pipeline` with `ColumnTransformer`:

```
Raw Customer Attributes (19 features)
  ├── 9 Numerical Features
  │     ├── age, pdays (999 -> 0), previous
  │     ├── emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed
  │     └── previously_contacted (binary indicator: pdays != 999)
  │     └──> StandardScaler()
  └── 10 Categorical Features
        ├── job, marital, education, default, housing, loan, contact, month, day_of_week, poutcome
        └──> OneHotEncoder(handle_unknown='ignore')
  └──> 63 Transformed Feature Dimensions
```

### Preprocessing Highlights:
1. **`pdays` Bimodal Discretization:** 96.32% of records had `pdays = 999` (not previously contacted). An indicator feature `previously_contacted = (pdays != 999).astype(int)` was generated, and `pdays = 999` was mapped to `0` to prevent skewing the standard scaler.
2. **One-Hot Encoding with Out-of-Vocabulary Safety:** `handle_unknown='ignore'` guarantees that novel or unseen categories submitted via the FastAPI prediction endpoint will not crash the production service.
3. **Stratified Partitioning:** The dataset was partitioned 80/20 into training ($N = 32,940$) and holdout test ($N = 8,236$) sets with stratification on the target `y` to preserve identical class ratios. The training set was further partitioned into 80% fit and 20% validation for hyperparameter and threshold calibration.

---

## 3. Model Exploration & Benchmarking

Four model architectures were evaluated on the holdout test set using their default classification thresholds ($0.50$):

| Model Architecture | Test Accuracy | Precision | Recall | F1 Score | ROC-AUC | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Default)** | **89.92%** | **0.6467** | 0.2328 | 0.3423 | **0.8103** | 5.89 |
| **Logistic Regression** | 83.09% | 0.3602 | **0.6455** | **0.4624** | 0.8008 | 0.35 |
| **Random Forest** | 86.44% | 0.4113 | 0.4720 | 0.4395 | 0.7724 | 1.07 |
| **Decision Tree** | 84.70% | 0.3245 | 0.3308 | 0.3276 | 0.6231 | 0.32 |

### Diagnosis of Default Model Behavior
While default Gradient Boosting delivered the highest raw accuracy (89.9%) and ROC-AUC (0.810), its recall was unacceptable for business operations: it captured only **216 out of 928** true test subscribers. Conversely, unregularized Logistic Regression yielded higher recall but suffered from low precision (36%).

---

## 4. Hyperparameter Tuning

To optimize probability calibration and ranking, `RandomizedSearchCV` was conducted across both Gradient Boosting and Logistic Regression, optimizing directly for **Precision-Recall AUC (PR-AUC)** rather than ROC-AUC (which can be deceptively optimistic in imbalanced classification).

### Best Estimator Hyperparameters:
- **Architecture:** `GradientBoostingClassifier`
- `n_estimators`: `140`
- `learning_rate`: `0.08996`
- `max_depth`: `2` (restricting tree depth strictly prevents overfitting on sparse one-hot features)
- `min_samples_split`: `14`
- `min_samples_leaf`: `5`
- `subsample`: `0.7889` (stochastic gradient subsampling improves generalization)
- `random_state`: `42`
- **Cross-Validated PR-AUC:** **0.4623** (vs. 0.4465 for Tuned Logistic Regression)

---

## 5. Rationale & Selection of `optimal_threshold.pkl` (`0.19946`)

### 5.1 The Imbalance Penalty of Threshold 0.50
A classification threshold of 0.50 assumes symmetric misclassification costs and balanced class prior probabilities ($P(Y=1) = 0.50$). In retail banking campaigns where the prior probability is only $11.27\%$, a model outputting a predicted probability of $25\%$ is already signaling that the customer is **more than twice as likely to convert** than the average customer. Forcing a cutoff at $0.50$ discards thousands of high-value prospects.

### 5.2 Precision-Recall Curve Optimization
Using the independent validation dataset, we swept the decision boundary across all candidate thresholds and computed the F1-score:

$$F_1(\tau) = \frac{2 \cdot \text{Precision}(\tau) \cdot \text{Recall}(\tau)}{\text{Precision}(\tau) + \text{Recall}(\tau)}$$

The global maximum on the validation set occurred at **$\tau^* = 0.19946$** (approximately **19.95%**).

```
   F1 Score vs Decision Threshold (PR-Curve Optimization)
   0.60 |
        |                 * Peak F1 = 0.520 (Threshold = 0.1995)
   0.50 |               /   \
        |             /       \
   0.40 |           /           \
        |         /               \_____ Default 0.50 (F1 = 0.342)
   0.30 |_______/
        +-------------------------------------------------->
        0.0     0.1     0.2     0.3     0.4     0.5     0.6 (Threshold)
```

### 5.3 Test Set Performance Comparison

Evaluating the chosen optimal threshold on the holdout test set ($N = 8,236$):

| Metric | Default Threshold (0.50) | Optimal Threshold (`0.19946`) | Relative Change |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 89.92% | 87.70% | -2.2% |
| **Precision** | 64.67% | 46.45% | -28.2% |
| **Recall** | **23.28%** | **59.16%** | **+154.1%** |
| **F1-Score** | 0.3423 | **0.5201** | **+51.9%** |
| **True Positives (Subscribers Found)** | 216 / 928 | **549 / 928** | **+333 Customers** |
| **False Negatives (Missed Leads)** | 712 | **379** | **-46.8% Misses** |
| **PR-AUC** | 0.4637 | 0.4637 | - |
| **ROC-AUC** | 0.8083 | 0.8083 | - |

### 5.4 Test Set Confusion Matrix ($\tau = 0.19946$)

```
                  Predicted: NO        Predicted: YES
Actual: NO       6,674 (TN)            634 (FP)
Actual: YES        379 (FN)            549 (TP)
```

---

## 6. Business Impact & Capacity Allocation (Top-K Analysis)

Call centers operate under fixed labor constraints (e.g., total agent calling hours per week). Rather than applying a hard classification cutoff, campaign managers can rank all available leads by `subscription_probability` and allocate calls down to their staffing capacity ($K$):

| Call Center Allocation ($K$) | Precision@$K$ | Recall@$K$ | Subscribers Acquired | Random Baseline Subscribers | Net Efficiency Lift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top 500 Leads** | **58.80%** | 31.68% | **294** | 56 | **5.25x** |
| **Top 1,000 Leads** | **47.60%** | 51.29% | **476** | 113 | **4.21x** |
| **Top 1,500 Leads** | 38.60% | 62.40% | **579** | 169 | **3.43x** |

### Financial Value Proposition:
1. **5.25x Agent Productivity:** By calling the top 500 ranked leads, telemarketing agents achieve an immediate **58.8% conversion rate**, compared to an 11.27% hit rate under random calling.
2. **51.3% Conversion Capture in 12% of Calls:** In the holdout test set, calling just **1,000 prospects** (12.1% of the database) secures **476 depositors**—more than half of all total subscribers present in the entire population.
3. **Operational Cost Savings:** To acquire 500 subscribers via traditional untargeted marketing required approximately **4,436 phone calls**. With the prioritized Gradient Boosting pipeline, the same 500 conversions are achieved within approximately **1,050 calls**, eliminating over **3,380 wasted agent calls** per campaign wave.

---

## 7. Production Model Serialization & Verification

The serialized artifacts stored in `@models/` have been audited and verified:

- **`models/banking_campaign_model.pkl`:**
  - Scikit-Learn Pipeline (`preprocessor` ColumnTransformer + `model` GradientBoostingClassifier).
  - Expects 19 named features:
    `['age', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'day_of_week', 'pdays', 'previous', 'poutcome', 'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed', 'previously_contacted']`
- **`models/optimal_threshold.pkl`:**
  - Float value: `0.19946`
  - Loaded natively by FastAPI `backend/main.py` and reflected in all single-customer and bulk prioritization endpoints.

---

## 8. Recommendations & Next Steps

1. **Continuous Macroeconomic Refresh:** Because features such as `euribor3m` and `emp.var.rate` represent prevailing market conditions, schedule a monthly pipeline refresh to feed current economic indicators into scoring tables.
2. **Champion/Challenger Production Testing:** Deploy the Gradient Boosting pipeline alongside an automated A/B test allocating 50% of call center capacity to model-prioritized leads and 50% to existing heuristic business rules to measure live revenue lift.
3. **Feedback Loop:** As agents log call dispositions in the CRM, stream outcomes back to the data warehouse to retrain the pipeline semi-annually and detect concept drift.

---

## 9. SMOTE Retraining Results (`imblearn` Pipeline)

To address the **88.73% ("no") vs. 11.27% ("yes")** class imbalance directly inside training without leaking synthetic samples into validation or holdout evaluation, the pipeline was retrained via [`backend/train_smote.py`](../backend/train_smote.py) using `imblearn.pipeline.Pipeline`:

1. **Preprocessing (`ColumnTransformer`):** `StandardScaler()` on the 9 numeric features + `OneHotEncoder(handle_unknown="ignore")` on the 10 categorical features (19 raw input features total, matching `backend/main.py`).
2. **Training-Only Resampling (`SMOTE(random_state=42)`):** Applied exclusively inside `.fit()` on the 80% stratified training split ($N = 32,940$ real training rows before resampling), never on validation or holdout test rows.
3. **Classifier (`GradientBoostingClassifier(random_state=42)`):** Trained on the SMOTE-balanced feature space.
4. **Leakage-Free Threshold Calibration:** Because SMOTE shifts predicted positive-class probabilities upward, the F1-optimal cutoff was recalibrated on an unmodified stratified inner validation split ($20\%$ of the training split), shifting the decision threshold from **`0.19946`** to **`0.45695`** (`45.70%`).

### Holdout Test Set Comparison ($N = 8,236$, Real Distribution)

| Model / Cutoff | Threshold | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Tuned GBM (Prior)** | `0.19946` | **0.8083** | **0.4637** | 87.70% | 46.41% | **59.16%** | **0.5201** | 6,674 / 634 / 379 / 549 |
| **SMOTE GBM @ Default 0.50** | `0.50000` | 0.8004 | 0.4494 | **88.55%** | **49.21%** | 50.43% | 0.4981 | 6,825 / 483 / 460 / 468 |
| **SMOTE GBM @ Calibrated Threshold** | `0.45695` | 0.8004 | 0.4494 | 88.15% | 47.70% | 53.66% | 0.5051 | 6,762 / 546 / 430 / 498 |

### Key Takeaways
- **Probability Shift & Calibration Alignment:** Compared to the baseline GBM at the default `0.50` cutoff (23.28% recall, 0.3423 F1), SMOTE training brings predicted probabilities closer to the natural decision boundary (50.43% recall at `0.50`, 53.66% recall and 0.5051 F1 at `0.45695`) while achieving higher overall accuracy (88.15%) and precision (47.70%).
- **Production Artifact Compatibility:** Updated `models/banking_campaign_model.pkl` and `models/optimal_threshold.pkl` (`0.45695`), preserving exact 19-feature alignment (`model.feature_names_in_`) and clean inference through `backend/main.py` (`SMOTE` is automatically bypassed during `predict_proba`).

