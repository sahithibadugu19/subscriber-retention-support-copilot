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
- Matplotlib
- Joblib
- ChromaDB
- ONNX MiniLM embeddings
- Pydantic
- LangChain
- OpenRouter API integration
- Git and GitHub

## Reproduce

### Repository

GitHub repository:

https://github.com/sahithibadugu19/subscriber-retention-support-copilot

### Requirements

- Python 3.12
- pip
- Git
- Internet connection for dependency installation and any configured external LLM API calls

### Step 1: Clone the repository

```bash
git clone https://github.com/sahithibadugu19/subscriber-retention-support-copilot.git
cd subscriber-retention-support-copilot
```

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

**Part D – RAG, Ticket Classification, Extraction and Copilot**

```bash
python src/part_d_rag.py
python src/part_d_classification.py
python src/part_d_extraction.py
python src/copilot.py
```

The scripts use the project data and previously generated outputs. Run the stages in sequence to reproduce the complete workflow.

The supplied `generate_data.py` and `src/mock_llm.py` files are retained without modification.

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

Cleaned datasets were stored under `data/clean/` and `data/cleaned/`.

Missing values were not artificially filled during the initial Part A cleaning process.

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
| Positive class | 1 – Churned |
| Negative class | 0 – Not churned |
| False Negative cost | ₹1,200 |
| False Positive cost | ₹300 |

The business cost formula is:

`Total Cost = (1200 × FN) + (300 × FP)`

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

A leakage experiment using Random Forest demonstrated unusually high performance when these columns were included. They were excluded from subsequent models because they reveal cancellation-related or future information unavailable at prediction time.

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

### Hyperparameter Tuning

GridSearchCV was performed using five-fold StratifiedKFold cross-validation on training data.

**Logistic Regression**

- Search values: `C = [0.01, 0.1, 1, 10, 100]`
- Best C: 100
- Mean CV F1: 0.507
- CV standard deviation: 0.035

**Random Forest**

- `n_estimators = [50, 100, 150]`
- `max_depth = [3, 4, 5, 6, 8]`
- `max_features = [3, 4, 5]`
- Total combinations: 45
- Total cross-validation fits: 225
- Best parameters: 100 estimators, depth 8, max features 5
- Mean CV F1: 0.439
- CV standard deviation: 0.061

### Cost-Based Threshold Selection

Thresholds from 0.10 to 0.90 were evaluated in increments of 0.05.

| Model | Best Threshold | Minimum Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,400 |
| Random Forest | 0.30 | ₹53,100 |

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
| Test Business Cost | ₹51,000 | ₹54,900 |

Business cost comparison:

| Strategy | Business Cost |
|---|---:|
| No retention action | ₹1,23,600 |
| Offer retention incentives to everyone | ₹1,13,100 |
| Logistic Regression | ₹51,000 |
| Random Forest | ₹54,900 |

Random Forest was retained as the final model because it achieved the lowest validation business cost. The model also achieved 80.00% test accuracy, 71.84% test recall and a 0.607 test F1-score.

Acceptance criteria:

| Criterion | Requirement | Random Forest Result | Status |
|---|---:|---:|---|
| Test cost | ≤ ₹74,160 | ₹54,900 | Pass |
| Test recall | ≥ 0.55 | 0.718 | Pass |
| Test F1 | ≥ 0.50 | 0.607 | Pass |

### Model Interpretation

Top Random Forest features:

| Feature | Importance |
|---|---:|
| `support_calls_90d` | 0.1961 |
| `recency_days` | 0.0906 |
| `tenure_months` | 0.0818 |
| `n_success_6m` | 0.0786 |
| `hd_hours_per_week` | 0.0668 |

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
- ₹54,900 test business cost

## Part C

Part C identifies subscriber segments, predicts next-cycle recharge amounts and prioritizes subscribers using revenue at risk.

### K-Means Clustering

K-Means clustering used three numerical features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

StandardScaler was applied before clustering.

K values from 2 to 8 were evaluated.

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

K=4 was selected by balancing the elbow pattern, silhouette score and business interpretability. Four clusters provide useful subscriber groups for targeted retention strategies.

### Segment Profiling

| Segment ID | Subscribers | Mean Tenure | Mean Hours | Mean Recharge (₹) | Churn Rate |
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

A new subscriber with tenure of 4 months, 15 weekly viewing hours and a monthly recharge of ₹520 was assigned to Segment 3 (At-Risk). Manual centroid-distance assignment matched `KMeans.predict()`.

All 2,400 subscriber assignments were saved to `outputs/segments.csv`.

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

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | N/A | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Ridge Regression was selected for the revenue-at-risk calculation because it showed more stable coefficients in the presence of multicollinearity.

Coefficient stability was compared using five different 80% training-data subsamples:

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

Ridge showed lower coefficient variation than Linear Regression.

### Revenue at Risk

The tuned Ridge Regression model was used to predict next-cycle recharge for all 480 test subscribers.

Revenue at risk was calculated as:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

The top 15 subscribers were selected by descending revenue at risk.

| Metric | Result |
|---|---:|
| Test subscribers evaluated | 480 |
| Priority subscribers selected | 15 |
| Total revenue at risk | ₹8,716.53 |
| Actual churners among top 15 | 12 |

The spend model was trained using active subscribers but applied to all 480 test subscribers. Predictions for churned subscribers therefore represent estimates of potential next-cycle recharge value, not observed future recharge amounts.

Test-set outcomes are already known and are used here for illustrative retention prioritization, not as a forward-looking evaluation of future retention performance.

The priority list is saved to `outputs/retention_priority.csv`.

### Part C Outcome

- Four subscriber segments identified.
- Ridge Regression achieved a test R² of 0.993.
- Ridge showed lower coefficient variation than Linear Regression.
- ₹8,716.53 total revenue at risk among evaluated test subscribers.
- Top 15 subscribers prioritized, including 12 actual churners.


## Part D

Part D extends the project with an AI-powered customer support workflow using Retrieval-Augmented Generation (RAG), ticket classification, structured information extraction and a retention copilot.

### 10.1 Policy Document Retrieval using RAG

Five policy documents were used as the knowledge base:

- Cancellation policy
- Plan change policy
- Recharge and refund policy
- Retention offers policy
- Technical support policy

The documents were split into **13 chunks** and indexed in ChromaDB using the `ONNXMiniLM_L6_V2` embedding model with 384-dimensional embeddings.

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

### 10.2 Ticket Classification

Support tickets were classified into relevant categories using zero-shot and few-shot classification approaches.

A total of 146 readable tickets were evaluated.

| Method | Correct Predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 123/146 | 84.25% |
| Few-shot | 142/146 | 97.26% |

Few-shot classification improved performance by providing examples of the expected ticket categories.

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

### 10.4 Retention Support Copilot

The retention copilot combines churn-risk information, subscriber and recharge data, and retrieved policy information to generate structured retention briefs.

The workflow generated retention briefs for the **top 15 priority subscribers**.

The batch results are saved in:

`outputs/retention_briefs.jsonl`

An individual brief for subscriber `TP00798` is also saved in:

`outputs/retention_brief_TP00798.json`

The brief for TP00798 includes:

- High churn risk.
- Churn probability of approximately 0.818.
- Predicted next-cycle recharge of approximately ₹973.55.
- Revenue at risk of approximately ₹795.995.
- Premium subscriber segment.
- Three failed recharges in the available six-month period.
- Suggested auto-renew setup call.
- Suggested seven-day grace-period extension.
- Eligibility note requiring verification of the 180-day restriction and active-offer or coupon restrictions.

The recommendations are decision-support suggestions and require verification against applicable policies and subscriber eligibility before action.

### 10.5 Part D Execution

Run the following scripts after completing Parts A, B and C:

```bash
python src/part_d_rag.py
python src/part_d_classification.py
python src/part_d_extraction.py
python src/copilot.py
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

Part A – Data Foundation: Generated, cleaned, audited and stored synthetic subscriber and recharge data in SQLite.

Part B – Churn Prediction: Developed and evaluated classification models, selecting Random Forest using validation business cost.

Part C – Segments, Spend Model and Revenue at Risk: Identified four subscriber segments, evaluated recharge prediction models and prioritized subscribers by revenue at risk.

Part D – AI Support Copilot: Implemented policy retrieval, ticket classification, Pydantic-based extraction and structured retention recommendations.

The selected Random Forest model achieved 80.00% test accuracy, 71.84% test recall, a 0.607 test F1-score and ₹54,900 test business cost.

The Part C analysis identified ₹8,716.53 in illustrative revenue at risk among the evaluated test subscribers.

The Part D workflow achieved 100% ChromaDB top-three retrieval on answerable evaluation questions and 97.26% few-shot ticket classification accuracy on readable tickets.

Overall, the project demonstrates how data analytics, machine learning, retrieval-augmented generation and structured LLM workflows can support more informed subscriber retention and customer-support decisions.

Data Disclaimer: All datasets used in this project are synthetic and intended for educational and analytical purposes. The results do not represent actual Tata Play customer records, revenue or operational performance.Select-String -Path README.md -Pattern '^## '