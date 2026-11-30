# Tata Play Subscriber Retention & Support Copilot

## 1. Project Overview

The Tata Play Subscriber Retention & Support Copilot is a data analytics and machine learning project designed to understand subscriber behaviour, identify customers who are likely to churn, and support customer retention decisions.

The project uses subscriber information, recharge transactions, subscription plans, and customer support data to build a churn prediction system.

The project is divided into three main parts:

- **Part A:** Data Foundation
- **Part B:** Churn Prediction
- **Part C:** Segments, Spend Model and Revenue at Risk

## 2. Business Problem

Customer churn occurs when subscribers stop using a service or discontinue their subscription.

Tata Play wants to identify subscribers who are likely to leave so that the retention team can take preventive action.

### Business Decision

| Item | Description |
|---|---|
| Business problem | Subscriber churn |
| Prediction target | `churned` |
| Prediction type | Binary classification |
| Positive class | 1 – Churned |
| Negative class | 0 – Not churned |
| False Negative cost | ₹1,200 |
| False Positive cost | ₹300 |

The objective is to identify potential churners while minimizing business costs.

## 3. Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SQLite
- Joblib
- VS Code
- Git and GitHub

## 4. Project Structure

```text
subscriber-retention-support-copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── processed/
│   └── policies/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── cluster_metrics.csv
│   ├── clustering_analysis.png
│   ├── segments.csv
│   └── retention_priority.csv
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── build_features.py
│   ├── prepare_dataset.py
│   ├── preprocess.py
│   ├── train_models.py
│   ├── tune_models.py
│   ├── threshold_analysis.py
│   ├── evaluate_test.py
│   ├── analyze_model.py
│   └── part_c.py
│
├── generate_data.py
├── audit_data.py
├── audit_recharges.py
├── create_database.py
├── run_queries.py
├── check_plans.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The project structure shows the main scripts and important output files. Additional generated files may also be present in the directories.*

## 5. Part A – Data Foundation

### 5.1 Data Generation

Generated synthetic datasets for:

- Subscribers
- Recharge transactions
- Support tickets
- Subscription plans
- Policy documents

**Note:** The datasets used in this project are synthetically generated for educational and analytical purposes. They do not represent actual Tata Play customer records.

### 5.2 Data Cleaning and Auditing

Performed data quality checks to identify:

- Duplicate records
- Missing values
- Invalid age values
- Inconsistent city names
- Inconsistent auto-renew values
- Invalid recharge amounts
- Duplicate recharge IDs
- Orphan recharge records

Cleaned datasets were saved in the `data/clean/` directory.

Missing values were not artificially filled during Part A cleaning.

### 5.3 Database Creation

Created an SQLite database named:

`data/tataplay.db`

Database tables:

- subscribers
- recharges
- plans

Final database row counts:

| Table | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

### 5.4 SQL Analysis

Executed SQL queries to analyze:

1. Revenue by subscription plan.
2. Subscribers without successful recharges.
3. City-wise subscriber rankings using window functions.
4. Running recharge totals for individual subscribers.

## 6. Part B – Churn Prediction You Can Trust

### 6.1 Business Problem and Decision Framing

The objective is to predict which subscribers are likely to churn during April 2026 using information available up to 31 March 2026, so that the retention team can take preventive action.

| Item | Description |
|---|---|
| Business decision | Identify subscribers who are likely to churn |
| Decision-making actor | Retention team |
| Expected action | Contact high-risk subscribers and provide suitable retention offers or support |
| Prediction target | `churned` |
| Prediction type | Binary classification |
| Target data type | Categorical (binary: 0 or 1) |
| Positive class | 1 – Churned |
| Negative class | 0 – Not churned |
| False Negative cost | ₹1,200 |
| False Positive cost | ₹300 |

**Class balance:**

- Total subscribers: 2,400
- Churned subscribers: 514
- Active subscribers: 1,886
- Churn percentage: 21.42%
- Non-churn percentage: 78.58%

A false negative means missing a subscriber who will churn, while a false positive means unnecessarily contacting a subscriber who would not churn.

The business cost formula is:

`Total Cost = (1200 × FN) + (300 × FP)`

### 6.2 Feature Engineering and Data Leakage Prevention

The modelling table was created using:

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`

The reference date was fixed at **2026-03-31**, ensuring that features only use information available before April 2026.

Three recharge-related features were engineered using the previous six months of recharge activity:

| Feature | Description |
|---|---|
| `n_success_6m` | Number of successful recharges in the previous six months |
| `n_failed_6m` | Number of failed recharges in the previous six months |
| `recency_days` | Days since the most recent successful recharge |

Subscribers without recharge records received zero for recharge counts. Recency was left missing when no successful recharge was available. There were 76 such subscribers.

The modelling table contains 2,400 subscriber records.

**Selected features**

The model uses 12 numerical features:

1. `tenure_months`
2. `age`
3. `add_on_count`
4. `monthly_recharge_inr`
5. `hours_watched_per_week`
6. `hd_hours_per_week`
7. `sports_hours_per_week`
8. `channels_watched`
9. `support_calls_90d`
10. `n_success_6m`
11. `n_failed_6m`
12. `recency_days`

Four categorical features:

1. `city`
2. `plan_id`
3. `payment_mode`
4. `auto_renew`

**Leakage columns excluded**

Two columns were excluded from the modelling features:

- `closure_request_logged` (categorical): Directly reveals cancellation-related activity.
- `next_cycle_recharge_inr` (numeric): Contains future information that would not be available at prediction time.

A leakage experiment was performed using Random Forest with 100 trees and `random_state=42`.

| Experiment | Validation Accuracy | Validation F1 |
|---|---:|---:|
| With leakage columns | Approximately 0.983 | Approximately 0.961 |
| Without leakage columns | Approximately 0.82 | Approximately 0.51 |

During the leakage experiment, missing values in `next_cycle_recharge_inr` were kept as NaN and handled by the numerical median imputer. They were not replaced with zero.

The leakage model achieved unusually high performance because it used information closely related to the outcome being predicted. These columns are unavailable at the prediction decision point and would give the model an unrealistic advantage, so the leakage model cannot be shipped.

Both leakage columns were excluded from all subsequent models.

**Train, validation and test split**

The dataset was first split into 80% development data and 20% test data using stratified sampling with `random_state=42`.

The remaining 80% was then split into 75% training and 25% validation data, also using stratification and `random_state=42`.

| Dataset | Total Records | Churned | Not Churned |
|---|---:|---:|---:|
| Training | 1,440 | 308 | 1,132 |
| Validation | 480 | 103 | 377 |
| Testing | 480 | 103 | 377 |

- **Training data:** Used to fit preprocessing, train models and perform cross-validation.
- **Validation data:** Used for model comparison, hyperparameter selection and decision-threshold selection.
- **Test data:** Kept separate and used only for final evaluation and scoring after the model and threshold were selected.

The test dataset was not used to fit preprocessing, tune hyperparameters or select the decision threshold.

**Anti-leakage precautions**

No imputer, scaler, encoder, or threshold search ever saw test rows. Preprocessing was fitted using training rows only, hyperparameter tuning used training data with cross-validation, model and threshold selection used validation results, and the test set was used only after those decisions were finalized for final evaluation and scoring.

### 6.3 Data Preprocessing

A single `ColumnTransformer` was created for numerical and categorical features.

| Feature Type | Preprocessing |
|---|---|
| Numerical | `SimpleImputer(strategy="median")` followed by `StandardScaler()` |
| Categorical | `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")` |
| Unknown categories | Handled using `handle_unknown="ignore"` |

The preprocessing transformer was included inside a Scikit-learn Pipeline for every model.

Important preprocessing results:

- Original numerical features: 12
- Original categorical features: 4
- Transformed feature count: 31
- Median age used for imputation: 38
- Training-set scaler mean for tenure: approximately 22.65 months
- Full-dataset mean tenure: approximately 22.46 months
- Missing values after preprocessing: 0

The difference between the training scaler mean and the full-dataset mean is expected because preprocessing was fitted only on training data. The training mean is calculated from the training subset, while the full-dataset mean includes validation and test records.

### 6.4 Baseline and Model Development

The following models were trained and evaluated using the training and validation datasets.

| Model | Training Accuracy | Validation Accuracy | Validation Precision | Validation Recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority Baseline | 0.786 | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Decision Tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Random Forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

The majority baseline predicts every subscriber as not churned. Although its accuracy is approximately 78.5%, it fails to identify churned subscribers, resulting in an F1-score of zero.

Logistic Regression provides a useful baseline with balanced precision and recall. The unrestricted Decision Tree and Random Forest achieve perfect training accuracy but lower validation performance, indicating overfitting.

**Decision Tree depth analysis**

Decision Tree models were evaluated using maximum depths from 1 to 10.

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

Depth 6 achieved the highest validation F1-score of approximately 0.545. As tree depth increases, training accuracy improves while validation performance eventually decreases, showing that the gap between training and validation performance widens. This happens because decision trees make greedy splits that repeatedly choose locally beneficial divisions and can learn training-specific patterns instead of generalizing well to unseen subscribers.

### 6.5 Hyperparameter Tuning

GridSearchCV was performed using training data only.

Cross-validation configuration:

- `StratifiedKFold`
- Number of folds: 5
- `shuffle=True`
- `random_state=42`
- Scoring metric: F1-score

**Logistic Regression**

Parameter search:

`C = [0.01, 0.1, 1, 10, 100]`

Best parameters:

| Parameter | Value |
|---|---:|
| C | 100 |
| Mean CV F1 | 0.507 |
| CV Standard Deviation | 0.035 |

**Random Forest**

Parameter search:

- `n_estimators = [50, 100, 150]`
- `max_depth = [3, 4, 5, 6, 8]`
- `max_features = [3, 4, 5]`

Total combinations: 45

Total cross-validation fits: 225

Best parameters:

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| max_depth | 8 |
| max_features | 5 |
| Mean CV F1 | 0.439 |
| CV Standard Deviation | 0.061 |

Logistic Regression showed more consistent performance across the cross-validation folds because its F1 standard deviation was lower (0.035 compared with 0.061). Lower variation across folds indicates more stable performance across different training and validation subsets. Random Forest had a slightly higher validation F1 after threshold selection, so both models were carried forward to cost-based threshold analysis.

### 6.6 Cost-Based Threshold Selection

The default classification threshold of 0.5 was not assumed to be optimal.

The tuned models generated churn probabilities using `predict_proba()` on the validation dataset.

Thresholds from 0.10 to 0.90 were evaluated in increments of 0.05.

For every threshold, false negatives and false positives were calculated using:

`Total Cost = (1200 × FN) + (300 × FP)`

**Best validation thresholds**

| Model | Best Threshold | Minimum Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹53,100 |

Random Forest was selected because it achieved the lowest validation business cost.

The model and threshold were selected using validation results, not test results.

### 6.7 Final Test Evaluation

After selecting the model and threshold, final evaluation was performed on the untouched test dataset.

**Confusion matrix counts**

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 275 | 102 | 17 | 86 |
| Random Forest | 310 | 67 | 29 | 74 |

**Final test metrics**

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 75.21% | 80.00% |
| Precision | 45.74% | 52.48% |
| Recall | 83.50% | 71.84% |
| F1-score | 0.591 | 0.607 |
| Test Business Cost | ₹51,000 | ₹54,900 |

**Business cost comparison**

| Strategy | Business Cost |
|---|---:|
| No retention action | ₹1,23,600 |
| Offer retention incentives to everyone | ₹1,13,100 |
| Logistic Regression | ₹51,000 |
| Random Forest | ₹54,900 |

Random Forest was selected because it achieved the lowest validation business cost, making it suitable for the retention team's cost-sensitive objective. Although Logistic Regression is easier to interpret and achieved a lower test cost, selecting a model based on test performance would introduce test-set bias. Random Forest provides better test accuracy and F1-score, while feature importance analysis helps the retention team understand the main churn-risk signals. Therefore, Random Forest was retained as the final model.

**Acceptance criteria**

| Criterion | Requirement | Random Forest Result | Status |
|---|---:|---:|---|
| Test cost | ≤ ₹74,160 | ₹54,900 | Pass |
| Test recall | ≥ 0.55 | 0.718 | Pass |
| Test F1 | ≥ 0.50 | 0.607 | Pass |

### 6.8 Model Interpretation

**Random Forest feature importance**

The top five features were extracted using the fitted pipeline's `get_feature_names_out()` method.

| Feature | Importance | Business Interpretation |
|---|---:|---|
| support_calls_90d | 0.1961 | Frequent recent support calls are an important churn-risk signal |
| recency_days | 0.0906 | Longer gaps since the last successful recharge may indicate reduced engagement |
| tenure_months | 0.0818 | Subscriber tenure contributes to churn-risk prediction |
| n_success_6m | 0.0786 | Successful recharge frequency provides information about subscriber activity |
| hd_hours_per_week | 0.0668 | HD viewing activity contributes to predicting subscriber behaviour |

Support calls in the last 90 days is the most important feature in the Random Forest model.

**Logistic Regression coefficient interpretation**

Selected coefficients:

| Feature | Coefficient | Interpretation |
|---|---:|---|
| support_calls_90d | +1.075 | More support calls are associated with higher churn probability |
| tenure_months | -0.511 | Longer subscriber tenure is associated with lower churn probability |
| n_failed_6m | +0.211 | More failed recharges are associated with higher churn probability |

Additional observations:

- `auto_renew_Yes` has a negative coefficient of approximately -1.324, indicating an association with lower churn.
- `recency_days` has a positive coefficient of approximately +0.273, indicating an association between longer recharge gaps and higher churn.

These coefficients describe associations learned by the model and do not prove that the features cause churn.

### 6.9 Model Saving, Reloading and Test Scoring

The selected Random Forest pipeline was saved as:

`outputs/churn_model.joblib`

The saved model was reloaded using Joblib and its predictions were compared with the original predictions. An assertion verified that the predictions were identical after reloading.

Final test predictions were saved in:

`outputs/test_scores.csv`

The file contains exactly 480 test subscriber records and the following columns:

- `subscriber_id`
- `churn_probability`
- `churned`

The churn probability represents the model's predicted probability of churn. The selected classification threshold is 0.30.

**Leakage prevention and execution order**

The following precautions were followed:

1. Subscriber records were split before fitting preprocessing.
2. Imputation, scaling and encoding were fitted using training data only.
3. Model training and GridSearchCV used training data only.
4. Model and threshold selection used validation data only.
5. Test data was reserved for final evaluation after model selection.
6. The test dataset was not used for feature selection, preprocessing fitting, hyperparameter tuning or threshold selection.

This workflow prevents information from the test dataset from influencing the model development process and provides a more reliable estimate of final model performance.

**Part B conclusion**

The project successfully developed a churn prediction pipeline using subscriber and recharge behaviour. Random Forest was selected using validation business cost and achieved 80.00% test accuracy, 71.84% test recall, a 0.607 test F1-score and a test business cost of ₹54,900.

The final model and test predictions were saved for use in subsequent revenue-at-risk and retention decision tasks.

## 7. Part C – Segments, Spend Model and Revenue at Risk

Part C focuses on identifying different subscriber segments, predicting their next-cycle recharge amount and prioritizing subscribers based on revenue at risk.

### 7.1 K-Means Clustering

K-Means clustering was performed using three numerical features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

StandardScaler was used to standardize the features before clustering.

K values from 2 to 8 were evaluated using inertia and silhouette scores.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

**Selected K = 4**

K=8 has lower inertia because increasing the number of clusters reduces within-cluster variation. K=2 has the highest silhouette score, indicating better separation into two broad groups. However, K=4 was selected by balancing the elbow pattern, silhouette score and business interpretability. Four clusters provide more useful subscriber groups for targeted retention strategies.

### 7.2 Segment Profiling and Naming

The four clusters were profiled using subscriber count, mean tenure, mean viewing hours, mean monthly recharge and churn rate.

| Segment ID | Subscribers | Mean Tenure | Mean Hours | Mean Recharge (₹) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| 0 | 593 | 23.58 | 7.08 | 301.33 | 22% |
| 1 | 543 | 34.16 | 22.24 | 559.73 | 13% |
| 2 | 480 | 34.20 | 33.64 | 942.32 | 11% |
| 3 | 784 | 6.32 | 14.85 | 513.51 | 33% |

**Segment names and recommended actions**

| Segment | Name | Recommended Action |
|---|---|---|
| 0 | Budget | Offer affordable recharge options and value bundles. |
| 1 | Regular | Encourage engagement through loyalty rewards. |
| 2 | Premium | Provide proactive support and personalized premium offers. |
| 3 | At-Risk | Prioritize retention calls and targeted save offers. |

Cluster IDs are arbitrary labels assigned by K-Means and do not represent an ordered ranking.

Churn rate was used only to understand and profile the resulting clusters. It was not used as an input feature during clustering.

**New subscriber assignment**

A new subscriber with the following details was assigned to one of the four clusters:

- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: ₹520

The existing StandardScaler was used to transform the subscriber's features. Euclidean distances to all four cluster centroids were then calculated manually.

| Segment ID | Distance |
|---|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

The nearest centroid was Segment 3 (At-Risk). The manual assignment matched the result from `KMeans.predict()`.

All 2,400 subscriber assignments were saved in `outputs/segments.csv`.

### 7.3 Collinearity Analysis

A correlation matrix was created using the following viewing-related features:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`

Feature pairs with an absolute correlation greater than 0.9 were identified.

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

These high correlation values indicate multicollinearity between viewing-related features. When highly correlated features are used together in regression models, it can become difficult to estimate their individual effects reliably.

### 7.4 Spend Prediction Models

Only active subscribers (`churned = 0`) were used for spend prediction.

The target variable was `next_cycle_recharge_inr`.

Seven numerical features were used:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

The data was divided into training and testing sets using an 80:20 split with `random_state=42`.

Three regression models were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression

Ridge and Lasso hyperparameters were tuned using GridSearchCV with five-fold cross-validation.

**Model performance**

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | N/A | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Ridge Regression was selected for the revenue-at-risk calculation.

Although Lasso achieved slightly lower MAE and RMSE, Ridge was preferred because the coefficient stability experiment showed that it produced more stable coefficients in the presence of multicollinearity. This was important because several viewing-related features were highly correlated.

**Lasso coefficient analysis**

The Lasso model assigned zero coefficients to:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

Lasso regularization shrinks less useful coefficients towards zero. When features are highly correlated, it can retain some features while removing others that provide overlapping information.

**Coefficient stability experiment**

Linear Regression and Ridge Regression were compared using five different 80% training-data subsamples.

The population standard deviation of the standardized `hours_watched_per_week` coefficient was calculated.

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

The population standard deviation was calculated using `np.std(..., ddof=0)`. Here, `ddof=0` specifies the population standard deviation.

Ridge Regression showed lower coefficient variation than Linear Regression. This demonstrates that Ridge regularization provides more stable coefficients in the presence of multicollinearity.


### 7.5 Revenue at Risk

The tuned Ridge Regression model was used to predict next-cycle recharge for all 480 test subscribers.

Although the spend model was trained using active subscribers only, it was applied to all 480 test subscribers, including churned subscribers.

Revenue at risk was calculated using:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

Subscribers were ranked in descending order of revenue at risk, and the top 15 were selected for retention prioritization.

**Results**

| Metric | Result |
|---|---:|
| Test subscribers evaluated | 480 |
| Priority subscribers selected | 15 |
| Total revenue at risk | ₹8,716.53 |
| Actual churners among top 15 | 12 |

The results help identify subscribers who combine high churn probability with high expected recharge value. This allows the retention team to prioritize subscribers who may represent greater potential revenue loss.

**Prediction note:** The spend model was trained using active subscribers. Therefore, predictions for churned subscribers represent estimates of their potential next-cycle recharge value rather than observed future recharge amounts.

**Important evaluation note:** Test-set outcomes are already known and are used here for illustrative retention prioritization, not as a forward-looking evaluation of future retention performance.

The final priority list is saved in `outputs/retention_priority.csv`.

## 8. Important Output Files

| File | Purpose |
|---|---|
| `outputs/initial_model_comparison.csv` | Initial model comparison |
| `outputs/tree_depth_analysis.csv` | Decision tree depth analysis |
| `outputs/grid_search_results.csv` | Hyperparameter tuning results |
| `outputs/threshold_analysis.csv` | Threshold-wise business costs |
| `outputs/best_thresholds.csv` | Selected thresholds |
| `outputs/final_test_comparison.csv` | Final test model comparison |
| `outputs/random_forest_feature_importance.csv` | Random Forest feature importance |
| `outputs/logistic_regression_coefficients.csv` | Logistic Regression coefficients |
| `outputs/churn_model.joblib` | Final selected churn prediction model |
| `outputs/test_scores.csv` | Test subscriber churn predictions |
| `outputs/cluster_metrics.csv` | Inertia and silhouette scores for K=2 to K=8 |
| `outputs/clustering_analysis.png` | Elbow and silhouette analysis plots |
| `outputs/segments.csv` | Segment assignments for all 2,400 subscribers |
| `outputs/retention_priority.csv` | Top 15 subscribers ranked by revenue at risk |

## 9. Installation and Execution

### Requirements

- Python 3.12
- pip
- Git

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd subscriber-retention-support-copilot
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with the actual GitHub repository URL after uploading the project.

### Step 2: Create virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Run the project

Run the scripts in the following order:

**Part A – Data Foundation**

```bash
python generate_data.py
python audit_data.py
python audit_recharges.py
python check_plans.py
python create_database.py
python run_queries.py
```

**Part B – Churn Prediction**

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

**Part C – Segments, Spend Model and Revenue at Risk**

```bash
python src/part_c.py
```

The Part B scripts should be executed in the specified order so that feature engineering, data splitting, model training, hyperparameter tuning, threshold selection and final test evaluation are performed correctly.

Part C uses the cleaned subscriber data and the test scores generated by Parts A and B. Therefore, execute Parts A and B before running Part C.

Running the generation and execution commands from the beginning recreates the synthetic datasets and downstream outputs.
## Part D

Part D extends the project with an AI-powered customer support workflow using Retrieval-Augmented Generation, ticket classification, structured information extraction and a retention copilot.

### Policy Document Retrieval using RAG

Five policy documents were used as the knowledge base:

- Cancellation policy
- Plan change policy
- Recharge and refund policy
- Retention offers policy
- Technical support policy

The documents were split into **13 chunks** and indexed in ChromaDB using the `ONNXMiniLM_L6_V2` embedding model.

RAG retrieval was evaluated using 16 questions:

- 12 answerable questions
- 4 unanswerable questions

| Retrieval Method | Evaluation Result |
|---|---:|
| ChromaDB Top-1 | 12/12 (100%) |
| ChromaDB Top-3 | 12/12 (100%) |
| Keyword Top-3 | 11/12 (91.67%) |

ChromaDB retrieved the relevant policy information for all 12 answerable evaluation questions in the top three results.

The four unanswerable questions were included to assess whether the system could distinguish unsupported questions from questions covered by the policy documents.

### Ticket Classification

Support tickets were classified into their relevant categories using zero-shot and few-shot classification approaches.

A total of 146 readable tickets were evaluated.

| Method | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 123/146 | 84.25% |
| Few-shot | 142/146 | 97.26% |

Few-shot classification improved performance by providing examples of the expected ticket categories.

The classification results were saved to `outputs/ticket_classification.csv`.

### Structured Ticket Extraction

Pydantic was used to validate structured information extracted from support tickets.

The extraction workflow processed 150 tickets and saved the results in:

`outputs/ticket_extraction.jsonl`

The structured output supports consistent extraction of ticket information for downstream customer-support workflows.

Pydantic validation was also tested with invalid values. For example, an urgency value of 9 was rejected by the validation rules.

### Retention Support Copilot

The retention copilot combines churn-risk information, subscriber and recharge data, and retrieved policy information to generate a structured retention brief.

The generated brief for subscriber `TP00798` includes:

- High churn risk
- Churn probability of approximately 0.818
- Predicted next-cycle recharge of approximately ₹973.55
- Revenue at risk of approximately ₹795.995
- Premium subscriber segment
- Three failed recharges in the available six-month period
- Suggested auto-renew setup call
- Suggested seven-day grace-period extension
- Eligibility note requiring verification of the 180-day restriction and active-offer or coupon restrictions

The brief is saved to:

`outputs/retention_brief_TP00798.json`

The recommendations are decision-support suggestions and require verification against the applicable policy and subscriber eligibility before action.

### Part D Outcome

- Five policy documents indexed into 13 chunks.
- ChromaDB achieved 100% top-three retrieval on the 12 answerable evaluation questions.
- Few-shot ticket classification achieved 97.26% accuracy on 146 readable tickets.
- Structured extraction processed 150 tickets.
- Pydantic validation rejected invalid urgency values.
- A structured retention brief was generated for subscriber TP00798.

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

## Conclusion

The Tata Play Subscriber Retention & Support Copilot combines data engineering, machine learning and LLM-based support workflows.

The project completed four major components:

- **Part A – Data Foundation:** Generated, cleaned, audited and stored synthetic subscriber and recharge data in SQLite.
- **Part B – Churn Prediction:** Developed and evaluated classification models, selecting Random Forest using validation business cost.
- **Part C – Segments, Spend Model and Revenue at Risk:** Identified four subscriber segments, evaluated recharge prediction models and prioritized subscribers by revenue at risk.
- **Part D – AI Support Copilot:** Implemented policy retrieval, ticket classification, Pydantic-based extraction and structured retention recommendations.

The selected Random Forest model achieved 80.00% test accuracy, 71.84% test recall, a 0.607 test F1-score and ₹54,900 test business cost.

The Part C analysis identified ₹8,716.53 in illustrative revenue at risk among the evaluated test subscribers.

The Part D workflow achieved 100% ChromaDB top-three retrieval on answerable evaluation questions and 97.26% few-shot ticket classification accuracy on readable tickets.

Overall, the project demonstrates how data analytics, machine learning, retrieval-augmented generation and structured LLM workflows can support more informed subscriber retention and customer-support decisions.

**Data Disclaimer:** All datasets used in this project are synthetic and intended for educational and analytical purposes. The results do not represent actual Tata Play customer records, revenue or operational performance.

