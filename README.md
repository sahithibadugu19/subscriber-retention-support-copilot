# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data engineering, machine learning and LLM-based project designed to support subscriber retention and customer support decisions.

The project addresses four major business challenges:

1. **Data Foundation:** Generate, audit, clean and store subscriber, recharge, plan and support-ticket data.
2. **Churn Prediction:** Identify subscribers who are likely to churn and estimate business risk using machine learning.
3. **Segmentation and Revenue at Risk:** Identify subscriber segments, predict next-cycle recharge amounts and prioritize high-risk subscribers.
4. **Support Copilot:** Use Retrieval-Augmented Generation (RAG), ticket classification, structured extraction and a retention copilot to support customer-service workflows.

All datasets are synthetically generated for educational and analytical purposes. They do not represent actual Tata Play customer records.

### Technologies Used

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- SQLite
- Joblib
- ChromaDB
- ONNX MiniLM embeddings
- Pydantic
- LangChain
- OpenRouter API integration
- Git and GitHub

### Package Versions

The project uses the following pinned package versions:

- pandas: 3.1.1
- numpy: 2.5.5
- scikit-learn: 1.9.1
- joblib: 1.6.0
- chromadb: 1.5.9
- langchain-core: 1.8.4
- pydantic: 2.14.4
- requests: 2.34.2
- onnxruntime: 1.32.0
- scipy: 1.18.1
## Reproduce




### Requirements

- Python 3.12
- pip
- Git
- Internet connection for dependency installation and any configured external LLM API calls

### Step 1: Open the project folder

Open the `subscriber-retention-support-copilot` folder in VS Code and open PowerShell in the project root directory.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 5: Execute the project

Run the stages in order because later stages depend on the data and outputs produced by earlier stages.

**Part A - Data Foundation**

```bash
python generate_data.py
python audit_data.py
python audit_recharges.py
python check_plans.py
python create_database.py
python run_queries.py
```

**Part B - Churn Prediction**

```bash
python src/build_features.py
python src/prepare_dataset.py
python src/preprocess.py
python src/train_models.py
python src/tune_models.py
python src/threshold_analysis.py
python src/evaluate_test.py
python src/analyze_model.py
```

**Part C - Segments, Spend Model and Revenue at Risk**

```bash
python src/part_c.py
```

**Part D - RAG, Ticket Classification, Extraction and Copilot**

```bash
python src/part_d_rag.py
python src/part_d_classification.py
python src/part_d_extraction.py
python copilot.py
```

The scripts use the project data and previously generated outputs. Run the stages in sequence to reproduce the complete workflow.

The supplied `generate_data.py` and `mock_llm.py` files are retained without modification.

## Part A

### Data Generation

Synthetic datasets were generated for:

- Subscribers
- Recharge transactions
- Support tickets
- Subscription plans
- Policy documents

Initial generated data:

| Dataset | Records |
|---|---:|
| Subscribers | 2,415 |
| Recharge transactions | 13,055 |
| Support tickets | 150 |
| Policy documents | 5 |

### Data Cleaning and Auditing

Data quality checks covered:

- Duplicate records
- Missing values
- Invalid age values
- Inconsistent city names
- Inconsistent auto-renew values
- Invalid recharge amounts
- Duplicate recharge IDs
- Orphan recharge records

Cleaned datasets were stored under `data/clean/`.

#### Detailed Cleaning Rules

**Subscriber Data**

1. Removed 15 exact duplicate rows, reducing the dataset from 2,415 to 2,400 records.
2. Converted age values to numeric format. Ages outside the valid range of 10–100 were replaced with missing values (NaN).
3. Standardized city names by removing extra spaces and normalizing capitalization.
4. Applied city mappings: Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi and Hyd → Hyderabad.
5. Standardized auto-renew values by trimming spaces, normalizing capitalization and mapping Y/N to Yes/No.
6. Preserved missing age and payment mode values without imputation.

**Recharge Data**

1. Removed 60 exact duplicate rows.
2. Removed 10 recharge records belonging to subscriber IDs not present in the cleaned subscriber dataset.
3. Converted recharge amounts to numeric values.
4. Rebuilt 364 non-numeric recharge amounts using the corresponding subscriber's monthly recharge amount.
5. Standardized recharge status values by removing extra spaces and converting them to lowercase.
6. Converted recharge dates into datetime format.

**Plans Data**

The original plans dataset was copied to `data/clean/plans.csv` without modification.

No missing values were artificially imputed during Part A cleaning.

Missing values were preserved during Part A cleaning. No imputation was performed at this stage. Imputation was handled later in Part B after splitting the data into training, validation and test sets to prevent data leakage.
### Detailed Data Quality Results

**Subscriber data**

- Initial rows: 2,415
- Duplicate rows: 15
- Unique subscriber IDs after deduplication: 2,400
- Blank age values: 99
- Invalid age values: 6
- Blank payment mode values: 116
- Distinct city values: 22
- Distinct auto-renew values before standardization: 6
- Blank next-cycle recharge values: 516

After cleaning:
- Subscribers retained: 2,400
- Missing age values: 104
- Missing payment mode values: 114
- Auto-renew values standardized to No (1,355) and Yes (1,045).

#### City Standardization

City names were standardized by removing extra spaces and applying
case-insensitive normalization. The following mappings were applied:

| Original City Name | Standardized City Name |
|---|---|
| Bangalore | Bengaluru |
| Bombay | Mumbai |
| Madras | Chennai |
| Calcutta | Kolkata |
| New Delhi | Delhi |
| Hyd | Hyderabad |

Final subscriber count by city:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

After cleaning, 514 subscribers were identified as churned,
representing 21.42% of the cleaned subscriber dataset.
**Recharge data**

- Initial rows: 13,055
- Duplicate rows removed: 60
- Orphan subscriber records removed: 10
- Non-numeric recharge amounts identified: 366
- Non-numeric amounts rebuilt using monthly recharge values: 364
- Final recharge rows: 12,985

Final recharge status counts:
- Success: 11,442
- Failed: 1,422
- Pending: 121

Successful recharge revenue: INR 6,457,573.

#### Raw Subscribers — Column-wise Audit

Dataset shape: **2,415 rows × 17 columns**

| Column | Data Type | Missing Count | Missing Percentage |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

#### Raw Recharges — Column-wise Audit

Dataset shape: **13,055 rows × 6 columns**

| Column | Data Type | Missing Count | Missing Percentage |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

### SQLite Database

The SQLite database was created at:

`data/tataplay.db`

Final database row counts:

| Table | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

### SQL Analysis

SQL queries were executed to analyze:

1. Revenue by subscription plan.
2. Subscribers without successful recharges.
3. City-wise subscriber rankings using window functions.
4. Running recharge totals for individual subscribers.

SQL queries are available in `sql/queries.sql`.

### SQL Query Results

**Q1. Revenue by subscription plan**

| Plan | Successful Revenue (INR) | Average Recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2. Subscribers without successful recharges**

- 76 subscribers had no successful recharge.
- 68 of these subscribers had zero tenure.
- An INNER JOIN would exclude subscribers without matching successful recharge records. A LEFT JOIN is required to retain them.

**Q3. City-wise rankings using window functions**

The analysis used `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()`.

Number of rank-1 rows by city using RANK():

| City | Rank-1 Rows |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

For Kolkata, the top four rows were:

| Subscriber | Spend | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`ROW_NUMBER()` can select exactly one top spender per city. `RANK()` and `DENSE_RANK()` retain ties, so they may return multiple top-ranked subscribers.

**Q4. Running successful recharge totals**

For subscriber `TP00010`, the query returned five successful recharge records. The final cumulative recharge amount was INR 2,490.

| Recharge ID | Recharge Date | Amount (INR) | Running Total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

### Part A Outcome

The project established a cleaned and structured data foundation for subsequent machine learning and support automation stages.

## Part B

### Business Problem and Prediction Target

The objective is to predict subscribers likely to churn during April 2026 using information available up to 31 March 2026.

| Item | Description |
|---|---|
| Business decision | Identify subscribers likely to churn |
| Decision-making actor | Retention team |
| Prediction target | `churned` |
| Prediction type | Binary classification |
| Positive class | 1 - Churned |
| Negative class | 0 - Not churned |
| False Negative cost | INR1,200 |
| False Positive cost | INR300 |

The business cost formula is:

`Total Cost = (1200 x FN) + (300 x FP)`

### Class Distribution

| Metric | Count |
|---|---:|
| Total subscribers | 2,400 |
| Churned subscribers | 514 |
| Active subscribers | 1,886 |
| Churn percentage | 21.42% |
| Non-churn percentage | 78.58% |

### Feature Engineering and Leakage Prevention

The modelling table was created using:

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`

The reference date was fixed at **2026-03-31**.

Three recharge-related features were engineered using the previous six months of recharge activity:

| Feature | Description |
|---|---|
| `n_success_6m` | Successful recharges during the previous six months |
| `n_failed_6m` | Failed recharges during the previous six months |
| `recency_days` | Days since the most recent successful recharge |

There were 76 subscribers without a successful recharge record for which recency remained missing.

The modelling table contains 2,400 subscriber records.

Twelve numerical and four categorical features were used.

The following leakage columns were excluded:

- `closure_request_logged`
- `next_cycle_recharge_inr`

A leakage experiment using Random Forest demonstrated unusually high performance when these columns were included.
**Leakage experiment results**

| Experiment | Accuracy | F1-score |
|---|---:|---:|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.820 | 0.510 |

The leakage columns artificially inflated model performance because they contained information related to the target or future events. Removing them produced a more realistic estimate of predictive performance.
They were excluded from subsequent models because they reveal cancellation-related or future information unavailable at prediction time.

#### Shared Feature Engineering

Recharge-related feature engineering is implemented in the shared root-level `features.py` module through the `build_recharge_features()` function.

Both Part B (`src/build_features.py`) and Part D (`copilot.py`) import and use this same function to calculate:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

The reference date is fixed at 2026-03-31 to ensure consistent six-month feature calculations across both workflows. Subscribers without successful recharges retain missing `recency_days` values, while missing recharge counts are represented as zero.

The shared implementation was verified against the original modelling table: all three recharge features matched exactly across all 2,400 subscribers, with 76 missing recency values.

### Dataset Splitting

The data was divided using stratified sampling and `random_state=42`.

| Dataset | Records | Churned | Not Churned |
|---|---:|---:|---:|
| Training | 1,440 | 308 | 1,132 |
| Validation | 480 | 103 | 377 |
| Testing | 480 | 103 | 377 |

Preprocessing was fitted on training data only. Validation data was used for model and threshold selection. The test set was reserved for final evaluation.

### Data Preprocessing

A Scikit-learn `ColumnTransformer` and Pipeline were used.

| Feature Type | Preprocessing |
|---|---|
| Numerical | Median imputation followed by StandardScaler |
| Categorical | Most-frequent imputation followed by OneHotEncoder |
| Unknown categories | `handle_unknown="ignore"` |

Important preprocessing results:

- Numerical features: 12
- Categorical features: 4
- Transformed feature count: 31
- Median age used for imputation: 38
- Training-set scaler mean for tenure: approximately 22.65 months
- Full-dataset mean tenure: approximately 22.46 months
- Missing values after preprocessing: 0

### Model Development

The following models were trained and evaluated:

| Model | Training Accuracy | Validation Accuracy | Validation Precision | Validation Recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.786 | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

The majority baseline failed to identify churned subscribers. Decision Tree and Random Forest showed signs of overfitting because of their perfect training accuracy and lower validation performance.

**Decision Tree Depth Analysis**

Decision Tree models were evaluated at maximum depths from 1 to 10 using the same training and validation datasets.

| Maximum Depth | Training Accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.862 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Depth 6 achieved the highest validation F1-score of 0.545. As depth increased beyond 6, training accuracy continued to improve while validation F1 declined, indicating overfitting. This experiment demonstrates why model complexity should be evaluated using validation performance rather than training accuracy alone.


### Hyperparameter Tuning

GridSearchCV was performed using five-fold StratifiedKFold cross-validation on the training data. The scoring metric was F1-score.

**Logistic Regression**

- Search values: `C = [0.01, 0.1, 1, 10, 100]`
- Parameter combinations: 5
- Total cross-validation fits: 25
- Best parameter: `C = 100`
- Mean CV F1: `0.5073`
- CV F1 standard deviation: `0.0352`

**Random Forest**

- `n_estimators = [50, 100, 150]`
- `max_depth = [3, 4, 5, 6, 8]`
- `max_features = [3, 4, 5]`
- Parameter combinations: 45
- Total cross-validation fits: 225
- Best parameters: `n_estimators = 100`, `max_depth = 8`, `max_features = 5`
- Mean CV F1: `0.4385`
- CV F1 standard deviation: `0.0614`

| Model | Combinations | CV Fits | Mean CV F1 | CV F1 Standard Deviation |
|---|---:|---:|---:|---:|
| Logistic Regression | 5 | 25 | 0.5073 | 0.0352 |
| Random Forest | 45 | 225 | 0.4385 | 0.0614 |

Logistic Regression showed more consistent performance across the five folds because its CV F1 standard deviation was lower. However, final model selection was based on validation business cost rather than CV F1 alone. Random Forest was selected because it achieved the lower validation cost.

### Cost-Based Threshold Selection

Thresholds from 0.10 to 0.90 were evaluated in increments of 0.05.

| Model | Best Threshold | Minimum Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR56,400 |
| Random Forest | 0.30 | INR53,100 |

Random Forest was selected because it achieved the lowest validation business cost.

### Final Test Evaluation

Confusion matrix counts:

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 275 | 102 | 17 | 86 |
| Random Forest | 310 | 67 | 29 | 74 |

Final test metrics:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 75.21% | 80.00% |
| Precision | 45.74% | 52.48% |
| Recall | 83.50% | 71.84% |
| F1-score | 0.591 | 0.607 |
| Test Business Cost | INR51,000 | INR54,900 |

Business cost comparison:

| Strategy | Business Cost |
|---|---:|
| No retention action | INR1,23,600 |
| Offer retention incentives to everyone | INR1,13,100 |
| Logistic Regression | INR51,000 |
| Random Forest | INR54,900 |

Random Forest was selected using validation results only because its minimum validation business cost (INR53,100) was lower than Logistic Regression's (INR56,400). On the untouched test set, Logistic Regression achieved a lower cost (INR51,000) than Random Forest (INR54,900). This difference is reported transparently; the final model was not changed based on test results, preserving the test set as an independent final evaluation.

Acceptance criteria:

| Criterion | Requirement | Random Forest Result | Status |
|---|---:|---:|---|
| Test cost | <= INR74,160 | INR54,900 | Pass |
| Test recall | >= 0.55 | 0.718 | Pass |
| Test F1 | >= 0.50 | 0.607 | Pass |

### Model Interpretation

Top Random Forest features:

| Feature | Importance |
|---|---:|
| `support_calls_90d` | 0.1961 |
| `recency_days` | 0.0906 |
| `tenure_months` | 0.0818 |
| `n_success_6m` | 0.0786 |
| `hd_hours_per_week` | 0.0668 |

Business interpretation:

- `support_calls_90d`: More recent support calls may indicate unresolved problems or subscriber dissatisfaction.
- `recency_days`: A longer gap since the last successful recharge may indicate reduced engagement.
- `tenure_months`: Subscriber tenure helps distinguish newer subscribers from established customers.
- `n_success_6m`: Successful recharge frequency reflects recharge engagement.
- `hd_hours_per_week`: HD viewing activity may help indicate content engagement.

These are model importance signals, not proof of causal relationships.

Support calls during the last 90 days was the most important feature.

Selected Logistic Regression coefficients:

| Feature | Coefficient |
|---|---:|
| `support_calls_90d` | +1.075 |
| `tenure_months` | -0.511 |
| `n_failed_6m` | +0.211 |

These values represent learned associations and do not establish causation.

### Model Saving and Test Scoring

The final Random Forest pipeline was saved to:

`outputs/churn_model.joblib`

The model was reloaded using Joblib, and an assertion verified that predictions remained identical after reloading.

Test predictions were saved to:

`outputs/test_scores.csv`

The file contains 480 test subscriber records with:

- `subscriber_id`
- `churn_probability`
- `churned`

The selected classification threshold is 0.30.

### Part B Outcome

The final Random Forest model achieved:

- 80.00% test accuracy
- 71.84% test recall
- 0.607 test F1-score
- INR54,900 test business cost

## Part C

Part C identifies subscriber segments, predicts next-cycle recharge amounts and prioritizes subscribers using revenue at risk.

### K-Means Clustering

K-Means clustering used three numerical features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

StandardScaler was applied before clustering.

K values from 2 to 8 were evaluated.

The K-Means models used `n_init=10` and `random_state=42`. The three clustering features were standardized using StandardScaler before fitting the models.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

### Selected K = 4

Although K=2 produced the highest silhouette score (0.420), it did not provide the same level of business segmentation. K=8 produced the lowest inertia, but inertia naturally decreases as the number of clusters increases. Therefore, neither metric alone determines the best K. K=4 was selected by balancing the elbow pattern, cluster separation and business interpretability.

### Segment Profiling
| Segment ID | Subscribers | Mean Tenure | Mean Hours | Mean Recharge (INR) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| 0 | 593 | 23.58 | 7.08 | 301.33 | 22% |
| 1 | 543 | 34.16 | 22.24 | 559.73 | 13% |
| 2 | 480 | 34.20 | 33.64 | 942.32 | 11% |
| 3 | 784 | 6.32 | 14.85 | 513.51 | 33% |

Segment names and recommended actions:

| Segment | Name | Recommended Action |
|---|---|---|
| 0 | Budget | Offer affordable recharge options and value bundles |
| 1 | Regular | Encourage engagement through loyalty rewards |
| 2 | Premium | Provide proactive support and personalized premium offers |
| 3 | At-Risk | Prioritize retention calls and targeted save offers |

Churn rate was used only to profile the resulting clusters, not as an input feature during clustering.

A new subscriber with tenure of 4 months, 15 weekly viewing hours and a monthly recharge of INR520 was assigned to Segment 3 (At-Risk). Manual centroid-distance assignment matched `KMeans.predict()`.

All 2,400 subscriber assignments were saved to `outputs/segments.csv`.

Segment IDs are arbitrary labels assigned by K-Means and have no
inherent ranking or order. The `churned` column was used only to
calculate and describe segment churn rates; it was not included in
the clustering features.

### Collinearity Analysis

The following viewing-related features were analyzed:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`

Feature pairs with absolute correlation greater than 0.9:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

These correlations indicate multicollinearity among viewing-related features.

### Spend Prediction

Only active subscribers (`churned = 0`) were used to train the spend prediction models.

The target was `next_cycle_recharge_inr`.

Seven numerical features were used:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

An 80:20 train-test split with `random_state=42` was used.

Models evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression

Ridge and Lasso hyperparameters were tuned using five-fold GridSearchCV.

The alpha search range for both Ridge and Lasso was:

`[0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]`

Five-fold cross-validation with R2 scoring was used to select the best alpha.

| Model | Best Alpha | CV R2 | Test R2 | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | N/A | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Lasso Regression assigned exactly zero coefficients to these features:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

This indicates that Lasso excluded these features from its final linear prediction equation through L1 regularization.

Ridge Regression was selected for the revenue-at-risk calculation because it showed more stable coefficients in the presence of multicollinearity.

Coefficient stability was compared using five different 80% training-data subsamples:

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

The stability experiment used five random 80% samples of the training data, with random seeds 0, 1, 2, 3 and 4. StandardScaler and each regression model were refitted for every sample. The population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient was compared. Ridge Regression reduced coefficient variation from 1.9451 to 0.8955, showing greater coefficient stability under multicollinearity.

Ridge showed lower coefficient variation than Linear Regression.

Lasso uses L1 regularization, which can shrink less useful coefficients
to exactly zero. When features are highly correlated, it may retain one
feature and eliminate another redundant feature without losing much
predictive information.

### Revenue at Risk

The tuned Ridge Regression model was used to predict next-cycle recharge for all 480 test subscribers.

Revenue at risk was calculated as:
`Revenue at Risk = Churn Probability x Predicted Next-Cycle Recharge`

The top 15 subscribers were selected by descending revenue at risk.

| Metric | Result |
|---|---:|
| Test subscribers evaluated | 480 |
| Priority subscribers selected | 15 |
| Total revenue at risk | INR8,716.53 |
| Actual churners among top 15 | 12 |

The spend model was trained using active subscribers but applied to all 480 test subscribers. Predictions for churned subscribers therefore represent estimates of potential next-cycle recharge value, not observed future recharge amounts.

Test-set outcomes are already known and are used here for illustrative retention prioritization, not as a forward-looking evaluation of future retention performance.

The priority list is saved to `outputs/retention_priority.csv`.

The `outputs/retention_priority.csv` file contains 15 records with these columns:

- `subscriber_id`
- `churn_probability`
- `predicted_next_recharge_inr`
- `revenue_at_risk_inr`
- `segment_name`
- `churned`

### Part C Outcome

- Four subscriber segments identified.
- Ridge Regression achieved a test R2 of 0.993.
- Ridge showed lower coefficient variation than Linear Regression.
- INR8,716.53 total revenue at risk among evaluated test subscribers.
- Top 15 subscribers prioritized, including 12 actual churners.


## Part D

Part D extends the project with an AI-powered customer support workflow using Retrieval-Augmented Generation (RAG), ticket classification, structured information extraction and a retention copilot.
### 10.0 LLM Client and API Reliability

The project uses a reusable LLM client implemented in `llm_client.py` to communicate with an OpenRouter-compatible chat completion API.

**Key features:**

- Supports deterministic offline testing through a mock LLM client.
- Supports live API requests using the `OPENROUTER_API_KEY` environment variable.
- Uses `openai/gpt-4o-mini` as the configured model.
- Handles HTTP errors, including authentication and invalid endpoint responses.
- Retries HTTP 429 rate-limit responses with exponential backoff.
- Warns when the generated response is truncated because of the token limit.

**Reliability evaluation:**

| Metric | Result |
|---|---:|
| Successful LLM calls | 30 |
| Total HTTP requests | 33 |
| Recovered HTTP 429 responses | 3 |

Three rate-limited requests were successfully recovered through retries. Authentication and invalid endpoint tests also verified HTTP 401 and HTTP 404 handling.

The client supports offline evaluation without requiring live API credentials. Live API usage requires a valid OpenRouter API key and may incur API costs.

### 10.1 Policy Document Retrieval using RAG

Five policy documents were used as the knowledge base:

- Cancellation policy
- Plan change policy
- Recharge and refund policy
- Retention offers policy
- Technical support policy

The documents were split into **13 chunks** and indexed in ChromaDB using the `ONNXMiniLM_L6_V2` embedding model with 384-dimensional embeddings.

The chunking configuration used a chunk size of 400 characters with an overlap of 60 characters. Each chunk stores its source filename and chunk index as metadata.

ChromaDB uses cosine distance. Similarity is calculated as `1 - cosine distance`, and the top three chunks are retrieved for each question.

The answer-generation workflow uses a similarity rejection threshold of 0.32. If the highest retrieved similarity is below this threshold, the system returns the fallback response:

`I don't have enough information to answer that.`

For questions that pass the threshold, the retrieved policy chunks are supplied to the LLM as context. The system prompt instructs the assistant to answer only from the supplied policies and not invent policy details.

RAG retrieval was evaluated using 16 questions:

- 12 answerable questions
- 4 unanswerable questions

| Retrieval Method | Evaluation Result |
|---|---:|
| ChromaDB Top-1 | 12/12 (100%) |
| ChromaDB Top-3 | 12/12 (100%) |
| Keyword Top-3 | 11/12 (91.67%) |

The evaluation results are saved in `outputs/rag_eval.csv`.

The unanswerable questions were included to assess whether the system could distinguish unsupported questions from questions covered by the policy documents.

The system also compares grounded and ungrounded answer generation:

| Evaluation | Result |
|---|---:|
| Grounded factual accuracy | 12/12 (100%) |
| Ungrounded factual accuracy | 0/12 (0%) |
| Correct fallback for unanswerable questions | 4/4 (100%) |

Grounded answers use retrieved policy context, whereas ungrounded answers are generated without policy context. This experiment demonstrates the importance of grounding answers in the approved policy documents.

The detailed results are saved in `outputs/rag_grounding_eval.csv`.

#### Chunk Size Comparison

Two chunking configurations were evaluated using the same five policy documents and 12 answerable questions.

| Configuration | Total chunks | Top-3 retrieval | Exact expected-fact matches |
|---|---:|---:|---:|
| 400 characters / 60 overlap | 13 | 12/12 (100%) | 12/12 (100%) |
| 200 characters / 30 overlap | 25 | 12/12 (100%) | 8/12 (66.67%) |

Smaller chunks retrieved the relevant policy documents, but four generated answers were incomplete or lacked the expected facts because character-based splitting can divide sentences and policy rules across chunks.

Therefore, the 400/60 configuration was retained because it produced better factual completeness in this evaluation.

The comparison results are saved in `outputs/rag_chunk_comparison.csv`.

### 10.2 Ticket Classification

Support tickets were classified into relevant categories using zero-shot and few-shot classification approaches.

A total of 146 readable tickets were evaluated.

| Method | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 123/146 | 84.25% |
| Few-shot | 142/146 | 97.26% |

Few-shot classification improved performance by providing examples of the expected ticket categories.

The weak zero-shot baseline produced 0 valid predictions out of 146 tickets because the generic prompt did not provide sufficient category guidance. The stronger zero-shot prompt produced 146 valid predictions, with 123 correct classifications (84.25%). Adding few-shot examples improved accuracy to 142/146 (97.26%).

**Few-shot misclassification analysis:**

Four tickets were misclassified:

| Ticket ID | Actual Category | Predicted Category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

The errors mainly involved mixed customer intents, misleading keywords and negation. For example, T0110 and T0136 explicitly state that the subscriber does not want to cancel, but the model predicts cancellation because of the word "cancel".

**Potential improvement:** Provide examples containing mixed intents and negative statements. Instruct the classifier to identify the customer's primary requested action, interpret negation correctly and distinguish the reason for a complaint from the requested service action.

**Reasoning and token-cost consideration:** A short internal classification rationale may help distinguish ambiguous requests, but longer reasoning prompts increase token usage, response latency and API cost. A concise classification instruction with targeted examples is a more practical first improvement.

The classification results were saved to `outputs/ticket_classification.csv`.

### 10.3 Structured Ticket Extraction

Pydantic was used to validate structured information extracted from support tickets.

The extraction workflow processed **150 tickets**.

The results were saved in:

`outputs/ticket_extractions.jsonl`

The latest extraction run produced:
- 118 successful extractions on the first attempt.
- 28 successful extractions after retry.
- 4 records requiring manual review.

Pydantic validation was also tested with invalid values. For example, an urgency value of 9 was rejected by the validation rules.

**Pydantic validation tests:**

- The string urgency value `"3"` was successfully converted to integer `3`.
- Urgency value `9` was rejected because the permitted range is 1–5.
- Category `"refund"` was rejected because it is not among the permitted category values: `billing`, `signal`, `plan_change`, `cancellation` and `other`.

**Extraction and retry analysis:**

The extraction workflow used a maximum of two retries after the initial attempt.

| Result | Tickets |
|---|---:|
| Successful on first attempt | 118 |
| Successful after retry | 28 |
| Requiring manual review | 4 |
| Total tickets | 150 |

There were 32 first-attempt failures:

- 16 non-JSON responses: 12 prose responses and 4 unreadable ticket responses.
- 16 schema-validation failures: 6 invalid urgency values and 10 invalid category values.

The workflow also recovered from 23 rate-limit (HTTP 429) responses through the LLM client's retry mechanism.

Additional extraction results:

- 31 tickets were classified with `wants_refund = true`.
- 75 records had a null subscriber ID.

**Manual-review handling:** Records that still failed after the allowed retries, including unreadable tickets, were not treated as successful extractions. They were identified for manual review rather than accepting invalid structured data.

### 10.4 Retention Support Copilot

The retention copilot generates structured, policy-informed retention recommendations for the top 15 subscribers in `outputs/retention_priority.csv`.

The workflow performs the following steps:

1. Loads the saved Random Forest churn model from `outputs/churn_model.joblib`.
2. Recalculates churn probabilities using the same 16 input features and feature order used during model training.
3. Assigns risk categories using the following thresholds:
   - High: churn probability >= 0.40
   - Medium: churn probability >= 0.20 and < 0.40
   - Low: churn probability < 0.20
4. Retrieves subscriber segment information from `outputs/segments.csv`.
5. Uses SQLite to retrieve subscriber tenure and count failed recharges over the six-month period from 30 September 2025 to 31 March 2026.
6. Retrieves the top three relevant chunks from the retention offers policy using ChromaDB and includes them as policy context in the LLM prompt.
7. Validates the generated recommendation using a Pydantic `RetentionBrief` model. Invalid responses are retried up to two additional times.

**Data consistency and validation checks:**

- Uses the shared `build_recharge_features()` function to maintain consistency with Part B.
- Recalculates churn probabilities and verifies them against the saved priority list.
- Checks SQLite tenure and failed-recharge counts against the shared feature-engineering results.
- Validates generated retention briefs using Pydantic, with up to two retries for invalid responses.

Each validated brief contains the subscriber ID, risk band, recommended action, policy source and eligibility note. Additional subscriber information, including churn probability, segment, recharge information and revenue at risk, is saved alongside the brief.

The batch results are saved in:

`outputs/retention_briefs.jsonl`

An individual brief for subscriber `TP00798` is also saved in:

`outputs/retention_brief_TP00798.json`

The TP00798 example contains:

- Churn probability: 0.8176 (81.76%).
- Risk category: High.
- Subscriber segment: Premium.
- Tenure: 13 months.
- Failed recharges: 3.
- Predicted next-cycle recharge: approximately INR973.55.
- Revenue at risk: approximately INR795.995.
- Recommended action: auto-renew setup call and a seven-day grace extension.
- Eligibility note requiring verification of the 180-day restriction and active-offer or coupon restrictions.

**Execution results:**

- Priority subscribers processed: 15.
- Validated retention briefs: 15.
- High-risk subscribers: 14.
- Medium-risk subscribers: 1.
- Low-risk subscribers: 0.
- Unique subscriber records saved: 15.

All 15 generated records were successfully parsed as JSON and contained the required fields. Recommendations are decision-support suggestions and require eligibility verification before implementation.

### 10.5 Part D Execution

Run the following scripts after completing Parts A, B and C:

```bash
python src/part_d_rag.py
python src/part_d_classification.py
python src/part_d_extraction.py
python copilot.py
```

### 10.6 Part D Outcome

- Five policy documents indexed into 13 chunks.
- ChromaDB achieved 100% top-three retrieval accuracy on the 12 answerable evaluation questions.
- Few-shot ticket classification achieved 97.26% accuracy on 146 readable tickets.
- Structured extraction processed 150 tickets.
- Four extraction records were identified for manual review.
- Fifteen structured retention briefs were generated.
- A detailed retention brief was generated for subscriber TP00798.

Part D demonstrates how retrieval, classification, structured extraction and LLM-powered recommendations can support customer-support and retention workflows.


## Limitations and Next Steps

### Limitations

1. **Synthetic Data:** The project uses synthetic datasets and does not represent actual Tata Play customer records or business outcomes.
2. **Model Generalization:** Churn prediction performance is based on the generated dataset. Real-world performance would require evaluation using genuine historical subscriber data.
3. **Test-Set Revenue Analysis:** Revenue-at-risk prioritization uses test-set churn probabilities and known test outcomes for illustrative analysis. It is not a forward-looking retention experiment.
4. **Spend Prediction:** The spend model was trained using active subscribers. Predictions for churned subscribers are estimates of potential recharge value.
5. **RAG Knowledge Base:** Retrieval quality depends on the completeness and accuracy of the five available policy documents.
6. **LLM Responses:** Generated classifications, extractions and retention suggestions require validation before being used in real customer interactions.
7. **Retention Recommendations:** Policy restrictions and subscriber eligibility must be verified before applying any suggested offer or action.
8. **External API Dependency:** Workflows using an external LLM API require valid API credentials and may depend on service availability.

### Next Steps

- Evaluate the churn model using real, time-based historical subscriber data.
- Monitor model performance and recalibrate decision thresholds as subscriber behaviour changes.
- Test retention strategies through controlled experiments.
- Expand the policy knowledge base with additional verified documents.
- Improve RAG evaluation using a larger set of answerable and unanswerable questions.
- Add human review and approval before executing retention actions.
- Integrate the copilot with a real customer-support platform after appropriate security and privacy checks.
- Monitor LLM output quality, retrieval accuracy and structured extraction errors.

### Conclusion

The Tata Play Subscriber Retention & Support Copilot combines data engineering, machine learning and LLM-based support workflows.

The project completed four major components:

Part A - Data Foundation: Generated, cleaned, audited and stored synthetic subscriber and recharge data in SQLite.

Part B - Churn Prediction: Developed and evaluated classification models, selecting Random Forest using validation business cost.

Part C - Segments, Spend Model and Revenue at Risk: Identified four subscriber segments, evaluated recharge prediction models and prioritized subscribers by revenue at risk.

Part D - AI Support Copilot: Implemented policy retrieval, ticket classification, Pydantic-based extraction and structured retention recommendations.

The selected Random Forest model achieved 80.00% test accuracy, 71.84% test recall, a 0.607 test F1-score and INR54,900 test business cost.

The Part C analysis identified INR8,716.53 in illustrative revenue at risk among the evaluated test subscribers.

The Part D workflow achieved 100% ChromaDB top-three retrieval on answerable evaluation questions and 97.26% few-shot ticket classification accuracy on readable tickets.

Overall, the project demonstrates how data analytics, machine learning, retrieval-augmented generation and structured LLM workflows can support more informed subscriber retention and customer-support decisions.

Data Disclaimer: All datasets used in this project are synthetic and intended for educational and analytical purposes. The results do not represent actual Tata Play customer records, revenue or operational performance.Select-String -Path README.md -Pattern '^## '
