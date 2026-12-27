# Customer Behavior Prediction Platform

A machine learning and deep learning platform designed to analyze historical retail transactions, predict customer churn, estimate customer lifetime value, forecast next-purchase timing, identify unusual customer behavior and support data-driven customer retention strategies.

## Project Status

**Week 4 · Day 20 — The technical report and handover guide are ready for review.** The local Docker deployment passed its functional checks. Fresh dashboard loads exceeded the three-second target.

[Technical report (PDF)](docs/Customer_Behavior_Report.pdf) · [Handover guide](docs/day20_handover.md) · [Demo and API guide](docs/day20_demo.md) · [OpenAPI contract](docs/openapi.json)

- Week 1: Data processing, exploratory data analysis and feature engineering — Completed.
- Week 2: Classical machine learning, CLV regression and customer segmentation — Completed.
- Day 11: Artificial Neural Network for churn prediction — Completed.
- Day 12: LSTM-based purchase timing prediction — Implemented and tested.
- Day 13: Autoencoder anomaly detection and configuration performance optimization — Implemented and tested.
- Day 14: SHAP global and local explainability — Implemented and tested.
- Day 15: LIME, SHAP–LIME comparison, partial dependence and business explanations — Implemented and tested.
- Day 16: FastAPI REST endpoints, PostgreSQL integration, CSV batch prediction and local performance verification — Completed.
- Day 17: Historical PostgreSQL population, Streamlit segmentation dashboard, interactive filters, churn-risk leaderboard, revenue analytics and forecasting — Implemented and tested.
- Day 18: Individual customer explanations, customer search, CSV batch upload and PDF/CSV downloads — Implemented and tested locally; browser upload/download acceptance remains outstanding.
- Day 19 — FastAPI, Streamlit and a restored PostgreSQL copy ran together under Docker Compose. See [Local Docker deployment](#local-docker-deployment).
- Day 20 — Reconciled seven churn models and 141 training epochs with the saved experiment logs. The report includes a three-page mathematics appendix.

## Review the results

The September 2011 snapshot contains 5,224 scored customers. The model flagged 3,344 (64.01%) at a 0.50 threshold. This rate describes predicted risk. The separate validation cohort contains 784 customers with known outcomes.

| Question | Evidence |
|---|---|
| Which customers may churn? | [LightGBM](docs/evaluation/churn.csv) led on validation ROC-AUC (0.8103) with 84.19% recall. XGBoost reached 100% recall by flagging everyone, including 335 false positives. |
| How much might customers spend? | [Extra Trees](docs/evaluation/clv.csv) achieved validation R² of 0.6607 and MAE of £465.33 for 90-day net spending. |
| How do customers differ? | [Clustering results](docs/evaluation/segments.csv) support four K-Means segments. The handover guide describes each group. |
| How did training progress? | [Epoch history](docs/evaluation/loss.csv) covers the ANN, LSTM and autoencoder. Pages 5–6 of the report plot the curves. |

See the [system architecture](docs/architecture.png), [database relationships](docs/er.png) and [dashboard workflow](docs/workflow.png). For the local rehearsal, follow [Local Docker deployment](#local-docker-deployment). It requires the trusted backup and local artifacts.

To rebuild the four CSV tables, run `python docs/evaluation/build_tables.py` from the repository root with the original experiment logs under `models_artifacts/`. You can also supply the extracted log directory as the first argument. The script overwrites the four tables without training models or accessing PostgreSQL.

**Open checks** include independent held-out evaluation, clean-machine deployment, browser batch uploads and downloads, fresh-load performance and final handover review. Recommendation outputs remain pending.

## Key Features

### Data Processing and Analytics

- Processing of 1,067,371 historical retail transaction records.
- Automated data cleaning, validation and duplicate removal.
- Explicit handling of missing customer identifiers, returns and invalid transactions.
- Exploratory analysis of revenue, customer behavior, products, countries and seasonal purchasing patterns.
- Generation of 20 historical predictors for 5,224 customers.
- Point-in-time feature engineering and temporal leakage prevention.

### Customer Churn Prediction

Implemented and evaluated seven classification models:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- K-Nearest Neighbors
- Artificial Neural Network

The classification workflow includes reproducible customer-level data splitting, training-only preprocessing, cross-validation, hyperparameter optimization and validation-based model comparison.

### Customer Lifetime Value Prediction

- Future customer value estimation using regression models.
- Historical customer spending and behavioral features.
- Evaluation using MAE, RMSE and R².
- Comparison against statistical baselines.

The current CLV target represents net customer spending over a defined 90-day future window rather than unrestricted lifetime revenue.

### Customer Segmentation

- K-Means clustering.
- Gaussian Mixture Models.
- Silhouette score and Davies-Bouldin index evaluation.
- Automated cluster profiling and business-oriented segment naming.

Four customer segments were identified:

| Segment | Customers |
|---|---:|
| High-Return Customers | 67 |
| Recent Declining Buyers | 179 |
| High-Value Active Customers | 2,566 |
| Dormant Low-Value Customers | 2,412 |
| Total | 5,224 |

### Deep Learning

#### Artificial Neural Network

A PyTorch-based binary classification network incorporating:

- Fully connected layers.
- Batch normalization.
- ReLU activation.
- Dropout regularization.
- Early stopping.
- Five-fold cross-validation.
- Best-weight restoration.
- Reproducible model persistence.

#### LSTM Purchase Timing Prediction

A PyTorch-based recurrent neural network that estimates the number of days until a customer's next purchase, conditional on purchasing within the 90-day prediction horizon.

The implementation includes:

- Chronologically ordered purchase sequences.
- Invoice-level purchase aggregation.
- Historical purchase amounts and purchase gaps.
- Product category encoding.
- Training-only feature normalization.
- Variable-length sequence batching.
- Packed sequence processing.
- Smooth L1 regression loss.
- Adam optimization.
- Early stopping and best-weight restoration.
- Five-fold cross-validation with isolated inner validation.
- Statistical baseline comparison.
- Model and preprocessing persistence.
- Prediction reproduction and artifact integrity verification.

#### Autoencoder Anomaly Detection

A PyTorch reconstruction model with architecture 8 → 6 → 3 → 6 → 8 and 155 trainable parameters. It uses eight historical behavioral features: monetary total, monetary average, purchase frequency, average basket size, return rate, purchase frequency trend, purchase gap variance and discount sensitivity.

Six nonnegative features receive log1p transformation, followed by standard scaling fitted exclusively on training customers. The model uses ReLU hidden activations, linear output, Adam optimization and mean squared reconstruction error. Early stopping monitors validation loss and restores the best checkpoint.

The anomaly threshold is the 95th percentile of validation reconstruction errors. Customers exceeding it are ranked for manual review, with feature-level reconstruction error contributions.

### SHAP Explainability

- TreeExplainer for the provisional LightGBM churn classifier.
- Global mean absolute SHAP importance and summary plots.
- Local feature contributions for every validation customer.
- Representative low-risk, high-risk and borderline customer selection.
- Interactive HTML force plots for the three representative customers.
- Raw log-odds additivity and reconstructed probability verification.
- Model identity, metadata, serialization and protected artifact verification.

### LIME, Partial Dependence and Business Explanations

- Training-only LIME reference data with reversible compact country encoding (21 compact features, 60 model features).
- Local explanations for the same three representative customers used by SHAP; 5,000 perturbations and 10 contributions per customer.
- SHAP–LIME comparison using feature overlap, direction agreement and rank correlation.
- Brute-force partial dependence on the validation partition for engagement, recency and purchase gap variance.
- Deterministic plain-language summaries using the three strongest nonzero SHAP factors and complementary LIME evidence.
- Strict CSV/JSON validation, model fingerprint checks, exclusive artifact publication and rollback.

## Model Performance

### Churn Classification

Validation results:

| Model | ROC-AUC |
|---|---:|
| LightGBM | 0.8103 |
| Random Forest | 0.8068 |
| Logistic Regression | 0.8043 |
| Artificial Neural Network | 0.8024 |
| K-Nearest Neighbors | 0.8017 |
| XGBoost | 0.7983 |
| Decision Tree | 0.7885 |

LightGBM is the current provisional churn model.

| Metric | Result |
|---|---:|
| Accuracy | 75.26% |
| Precision | 75.45% |
| Recall | 84.19% |
| F1-score | 79.58% |
| ROC-AUC | 0.8103 |
| Mean cross-validation ROC-AUC | 0.7978 |

The validation ROC-AUC and recall exceed the PRD targets. Mean cross-validation ROC-AUC remains slightly below 0.80.

### CLV Regression

Current provisional Extra Trees regression results:

| Metric | Validation Result |
|---|---:|
| MAE | 465.33 |
| RMSE | 2,993.83 |
| R² | 0.6607 |
| Mean cross-validation R² | 0.5067 |

Although validation R² exceeds the PRD target of 0.60, cross-validation performance remains below that target.

### Customer Segmentation

| Metric | Selected K-Means Model |
|---|---:|
| Number of clusters | 4 |
| Silhouette score | 0.3686 |
| Davies-Bouldin index | 1.0001 |

### LSTM Purchase Timing

| Architecture Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input dimensions | 11 |
| Hidden units | 32 |
| Recurrent layers | 1 |
| Maximum sequence length | 100 |
| Trainable parameters | 5,793 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Maximum epochs | 100 |
| Early stopping patience | 10 |
| Training customers | 1,565 |
| Validation customers | 335 |
| Best epoch | 20 |
| Completed epochs | 30 |

Validation performance:

| Model | MAE (days) | RMSE (days) | R² |
|---|---:|---:|---:|
| Mean baseline | 22.3974 | 26.1641 | -0.0009 |
| Median baseline | 22.1717 | 26.5533 | -0.0309 |
| LSTM | 20.0231 | 24.2402 | 0.1409 |

The LSTM reduced validation MAE by 10.60% compared with the mean baseline and 9.69% compared with the median baseline.

Five-fold cross-validation:

| Metric | Result |
|---|---:|
| Mean MAE | 20.6799 days |
| MAE standard deviation | 1.2465 days |
| Mean RMSE | 24.5437 days |
| Mean R² | 0.0670 |
| OOF MAE improvement over mean baseline | 5.86% |
| OOF MAE improvement over median baseline | 5.01% |

All five folds outperformed both statistical baselines.

### Autoencoder Anomaly Detection

| Metric | Official result |
|---|---:|
| Training customers | 3,656 |
| Validation customers | 784 |
| Reserved test customers | 784 |
| Input features | 8 |
| Trainable parameters | 155 |
| Completed epochs | 100 |
| Best epoch | 99 |
| Early stopping triggered | No |
| First epoch validation loss | 1.001383 |
| Best validation loss | 0.148819 |
| Validation loss reduction | 85.14% |
| Training duration | 123.61 seconds |
| Anomaly threshold | 0.48840578 |
| Flagged validation customers | 40 (5.10%) |
| Remaining validation customers | 744 |

The flagged proportion follows from percentile calibration and is not detection accuracy. No ground-truth anomaly labels are available. The validation partition is used for checkpoint selection and threshold calibration; independent anomaly generalization has not been established.

### SHAP Explainability

| Metric | Verified result |
|---|---:|
| Model | LightGBM |
| Experiment ID | `eba34d01aebc441f937ec833131f505d` |
| Evaluation partition | Validation |
| Customers | 784 |
| Transformed features | 60 |
| Local contribution records | 47,040 |
| Positive contributions | 7,619 |
| Negative contributions | 8,061 |
| Zero contributions | 31,360 |
| Maximum raw-score reconstruction error | 3.9968e-15 |
| Maximum probability reconstruction error | 4.9960e-16 |
| Official artifacts | 9 |
| Official artifact bytes | 8,624,458 |

Global feature importance:

| Feature | Mean absolute SHAP (log-odds) | Importance share |
|---|---:|---:|
| Engagement score | 0.497782 | 38.4729% |
| Recency days | 0.348954 | 26.9702% |
| Purchase gap variance | 0.065238 | 5.0422% |
| Gifts and stationery affinity | 0.063704 | 4.9236% |
| Historical CLV | 0.051640 | 3.9912% |

Engagement and recency account for approximately 65.44% of total mean absolute SHAP importance. These are model attribution measures, not causal effects or percentage-point changes in churn probability.

Representative customers:

| Risk type | Customer ID | Predicted churn probability | Predicted class |
|---|---:|---:|---:|
| Low risk | 13408 | 11.1405% | 0 |
| High risk | 14637 | 90.0478% | 1 |
| Borderline | 16305 | 49.7566% | 0 |

The low-risk and high-risk examples are selected by minimum and maximum predicted probability. The borderline example is the remaining customer closest to the 0.50 classification threshold. Ties are resolved deterministically by customer ID. These same examples are used for the LIME comparison.

SHAP contributions are computed in raw log-odds space. Applying the sigmoid to the base value plus the sum of contributions reconstructs the model probability. The transformed baseline is approximately 58.26%; it is not the mean validation probability.

### LIME and SHAP–LIME Comparison

| Risk type | Customer ID | LIME fidelity R² | Absolute approximation error | Top-10 overlap | Direction agreement |
|---|---:|---:|---:|---:|---:|
| Low risk | 13408 | 0.5964 | 0.1205 | 90% | 100% |
| High risk | 14637 | 0.4373 | 0.0271 | 70% | 100% |
| Borderline | 16305 | 0.2486 | 0.0597 | 80% | 87.5% |

The reference contains 3,656 training customers; explanations use three representatives from 784 validation customers. Mean feature overlap is 80%, mean direction agreement is 95.83% (23 of 24 shared contributions), and mean rank correlation is 0.8095. Dominant features agree for two of three customers. Mean local fidelity R² is 0.4275. LIME and the classifier agree on two of three classifications. The borderline customer's model probability is 0.497566 (class 0), while its LIME approximation is 0.557257 (class 1); this disagreement is retained rather than changing the model decision. SHAP log-odds contributions and LIME local probability weights are not directly comparable in magnitude. These three examples do not establish population-wide agreement.

### Partial Dependence

| Feature | Grid points | First mean probability | Last mean probability | Probability range |
|---|---:|---:|---:|---:|
| Engagement score | 50 | 0.7224 | 0.3678 | 0.3546 |
| Recency days | 50 | 0.4724 | 0.7079 | 0.2369 |
| Purchase gap variance | 50 | 0.5648 | 0.6075 | 0.0518 |

The brute-force analysis averages predictions across 784 validation customers at each grid point, using the 5th–95th percentile feature range in transformed feature space. The baseline mean probability is 0.574382. All 150 grid values were checked against manual calculations with zero recorded verification error. The results describe fitted-model behavior, not causal effects; correlated and derived features can produce unrealistic combinations.

### Business Explanations

Three deterministic summaries preserve the classifier probability, class, threshold and 90-day horizon. Each includes up to three ranked SHAP factors, human-readable feature values and complementary LIME evidence, including the borderline disagreement. Arbitrary-customer dashboard explanations are not yet implemented.

All reported supervised model results remain provisional. Independent test-set evaluation has not yet been performed.

## Day 16 — REST API and PostgreSQL Backend

The backend loads the existing fitted LightGBM churn classifier and Extra Trees CLV regressor at startup, verifies database readiness and schema compatibility, and reuses the initialized resources. Predictions are persisted in PostgreSQL using atomic transactions. Batch inference is vectorized and preserves input order. The models remain provisional; no independent test partition evaluation or model retraining is implied by serving verification.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Database and serving model readiness |
| GET | `/models/metadata` | Serving model and feature metadata |
| POST | `/predict` | Single customer churn and CLV prediction |
| POST | `/predict/batch` | Multipart CSV batch prediction |
| GET | `/docs` | Interactive OpenAPI documentation |
| GET | `/redoc` | API reference |

### Local backend operation

Activate `.demo` from the repository root. Review `.env.example` and configure the existing local PostgreSQL environment using `.env` without committing credentials. Keep Docker Desktop running and ensure the existing `customer_behavior_postgres` container is healthy. The verified database is `customer_behavior` on `127.0.0.1:5432`. The database schema and fitted serving artifacts must already be available.

```powershell
docker ps
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect request schemas. The prediction input contains a customer ID, prediction date and 21 serving features. Batch requests use a multipart field named `file` with a UTF-8 CSV containing the corresponding 23 columns. The configured limits are 10,000 rows and 10,485,760 bytes. Invalid CSV inputs return 422; configured upload/row limit violations return 413. Inference failures return 500 and persistence failures return 503. Batch validation rejects invalid records before persistence; database failures roll back the transaction.

### Verified local performance

| Batch records | Request duration (s) | Records/second |
|---:|---:|---:|
| 100 | 0.0915 | 1093.23 |
| 1,000 | 0.3415 | 2928.37 |
| 5,000 | 1.6642 | 3004.40 |
| 10,000 | 3.2074 | 3117.77 |

The 10,001-row request returned HTTP 413 with zero database writes. All accepted capacity scenarios verified response ordering, unique prediction identifiers, database consistency, connection pool recovery and unchanged permanent table counts.

Single-customer latency was measured with 10 warm-up requests and 100 sequential measured requests using TestClient, actual serving models and isolated PostgreSQL persistence.

| Metric | Milliseconds |
|---|---:|
| Minimum | 29.9103 |
| Mean | 35.3253 |
| Median | 34.4822 |
| p95 | 39.3259 |
| p99 | 43.9662 |
| Maximum | 109.1157 |

The local p95 meets the PRD target of below 400 ms. These are local measurements, not a deployed network or concurrent-user service-level guarantee.

### Day 16 verification

- Full regression: 4,768 tests passed; the additional latency test passed separately (4,769 distinct verified tests across the two runs).
- Source statement coverage: 93.94% (9,076/9,661).
- API statement coverage: 99.62% (1,044/1,048).
- Combined statement coverage: 94.50% (10,120/10,709), measured before adding the latency test.
- All 83 protected dataset and artifact files remained unchanged in the full regression SHA-256 comparison.
- Ruff, compilation, dependency integrity and Git diff checks passed before the latency test addition.
- Third-party deprecation warnings and the intentional duplicate-customer SQLAlchemy warning are documented limitations of the current test environment.

To include the actual PostgreSQL integration tests, use the existing local database with its test-schema isolation:

```powershell
$env:RUN_POSTGRES_INTEGRATION = "1"
python -m pytest tests -v --cov=src --cov=api --cov-report=term-missing --cov-fail-under=70
Remove-Item Env:RUN_POSTGRES_INTEGRATION
```

The integration tests use isolated schemas and verify permanent-table counts and artifact integrity. Full clean-environment reproduction remains a later deployment milestone.

## Day 17 — Streamlit Analytics Dashboard

The dashboard reads persisted customer, segment, prediction and transaction data from PostgreSQL. Ordinary analytics views do not invoke the trained models directly. Historical data population and batch scoring reuse existing artifacts without retraining. The supporting `frontend/data_service.py` module separates database retrieval, validation, aggregation, filtering and forecasting from presentation in `frontend/dashboard.py`.

### Historical database population

| Table | Records |
|---|---:|
| Customers | 5,942 |
| Transactions | 1,033,036 |
| Segments | 5,224 |
| Predictions | 5,224 |
| Total | 1,049,426 |

The import preserves anonymous transactions for revenue analytics; 718 customer identities have no prediction in the configured snapshot. All 5,224 persisted predictions were reconciled with the existing serving models. The snapshot date is September 1, 2011, with a 90-day horizon and a 0.50 churn threshold. The historical import and scoring operations are already complete in the verified local database; do not rerun the initial import against populated tables.

### Dashboard functionality

- **Customer Segmentation:** four segments, 41 scored countries, customer counts, predicted churn rates, average predicted CLV, interactive distribution and churn charts and a segment summary table. Segment, country and predicted value-tier filters combine with AND across filter groups and OR within each group. Empty UI selections mean unrestricted filtering.
- **Churn Risk Leaderboard:** customers classified as churn risks, prioritized by predicted value tier and then by `max(predicted_clv, 0) × churn_probability`. Deterministic tie-breaking preserves stable rankings. The default display is 20 customers, with a maximum of 100 visible rows; the data service supports the full ranked population. The priority score is a heuristic, not a calibrated estimate of financial loss.
- **Sales & Revenue Trends:** gross revenue, return value, net revenue, purchase order counts, interactive historical charts, monthly tables and a three-month recursive moving-average forecast. Revenue analytics include eligible anonymous purchases and returns and are independent of customer filters.

Value tiers are assigned from the complete scored population using the configured 25th and 75th percentiles of predicted CLV; filtering does not recompute these boundaries. Predicted value tiers are distinct from behavioral segment names.

| Snapshot metric | Result |
|---|---:|
| Scored customers | 5,224 |
| Predicted churn customers | 3,344 |
| Predicted non-churn customers | 1,880 |
| Predicted churn rate | 64.01% |
| Average predicted CLV | £482.51 |
| High Value customers | 1,306 |
| High Value customers at risk | 131 |
| Lower CLV quantile | £89.35 |
| Upper CLV quantile | £391.71 |

These are model predictions, not observed churn outcomes or independently validated model performance.

### Historical revenue and forecast

| Metric | Result |
|---|---:|
| Gross revenue | £19,643,861.64 |
| Return value | £716,462.57 |
| Net revenue | £18,927,399.07 |
| Purchase orders | 39,516 |
| Purchased units | 11,188,061 |
| Average gross purchase order value | £497.11 |
| Return value rate | 3.65% |
| Historical months | 25 |
| Complete forecast training months | 23 |

The forecasting service conservatively excludes both boundary months from the training history, using January 2010 through November 2011. The December 2011 partial actual remains visible separately. The forecast is recursive: each new estimate enters the next three-month moving average.

| Forecast month | Predicted net revenue |
|---|---:|
| December 2011 | £1,166,721.83 |
| January 2012 | £1,218,515.86 |
| February 2012 | £1,270,787.41 |

This is an illustrative historical forecast, not a current revenue forecast. It does not model seasonality or provide prediction intervals; independent forecast accuracy has not been established.

### Local dashboard operation

Activate the existing `.demo` environment in the repository root, configure the local database through `.env` as described in Day 16, and ensure the existing PostgreSQL container, populated tables and fitted artifacts are available. Do not commit credentials. The dashboard reads PostgreSQL directly; the FastAPI server is not required for ordinary Day 17 analytics views.

```powershell
docker ps --filter "name=customer_behavior_postgres"
python -m streamlit run frontend/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. Dashboard settings, including the cache TTL (300 seconds), tier labels and quantiles, leaderboard default limit, forecast window and horizon, currency and segment colors, are defined in `config/config.yaml`. The application uses cached data and a cached database manager, with read-only analytics queries.

### Performance optimization and acceptance

Profiling identified library initialization and first-chart creation as significant costs. The segmentation charts were changed to Plotly Graph Objects, while Plotly Express imports were deferred to views that require them. The isolated five-trial-per-method benchmark showed a 32.15% reduction in median chart preparation time (1.668 s to 1.132 s).

| Local benchmark metric | Baseline mean | Optimized mean |
|---|---:|---:|
| Initial AppTest | 8.484 s | 3.206 s |
| Import plus initial AppTest | 10.433 s | 4.970 s |
| Cached segmentation | 514.21 ms | 140.74 ms |
| Combined filtering | 386.45 ms | 117.76 ms |
| First leaderboard navigation | 354.87 ms | 526.33 ms |
| Initial revenue navigation | 2.067 s | 1.693 s |
| Cached revenue | 546.25 ms | 179.87 ms |

The benchmark used three independent Python processes and 30 cached segmentation reruns per implementation. Initial AppTest execution improved by 62.21%; cached segmentation improved by 72.63%. All cached runs met the three-second reference, but none of the three optimized independent initial AppTest runs did (3.086–3.339 s). First leaderboard navigation became slower, consistent with deferred initialization, although its exact cause was not isolated.

A local browser DevTools observation recorded LCP 5.32 s (heading element), CLS 0.00 and INP 40 ms. LCP is not a full-view completion measurement. **The PRD's under-three-second initial full segmentation view requirement is not yet demonstrated.** Day 19 browser results appear below. Local AppTest timings do not measure browser-side rendering or deployed concurrent-user performance.

### Day 17 verification

| Test category | Passed |
|---|---:|
| Dashboard data-service unit tests | 77 |
| Streamlit interaction tests | 11 |
| Live PostgreSQL dashboard integration tests | 2 |
| Permanent dashboard suite | 90 |
| Full project regression | 4,994 |

Full regression completed in 733.67 seconds, with zero failures and 936 warnings. The warnings include third-party deprecations and previously documented test-environment warnings.

| Coverage scope | Covered / statements | Statement coverage |
|---|---:|---:|
| Core source (`src`) | 9,375 / 9,991 | 93.83% |
| API (`api`) | 1,044 / 1,048 | 99.62% |
| Frontend (`frontend`) | 540 / 549 | 98.36% |
| Combined | 10,959 / 11,588 | 94.57% |

The core source coverage exceeds the PRD minimum of 70%. Ruff, compilation, dependency integrity and Git whitespace checks passed. The permanent database table counts remained unchanged after regression, with zero checked-out connections in the verification pool; count comparison alone does not verify every database field.

All 79 substantive artifacts (11 datasets and 68 model-related files) matched the Day 16 historical manifests by normalized relative path, byte size and SHA-256 hash. The historical 83-file count includes four empty `.gitkeep` placeholders excluded from the current manifest. No substantive artifacts were missing, added or modified in that comparison. The 11 datasets also matched the immediate pre-regression snapshot.

The three permanent dashboard test files are `tests/test_dashboard_data_service.py`, `tests/test_dashboard.py` and `tests/test_dashboard_integration.py`. Live dashboard integration tests read the populated local database. Run them with the existing opt-in flag:

```powershell
$env:RUN_POSTGRES_INTEGRATION = "1"
python -m pytest tests/test_dashboard_data_service.py tests/test_dashboard.py tests/test_dashboard_integration.py --cov=frontend --cov-report=term-missing -q
python -m pytest tests --cov=src --cov=api --cov=frontend --cov-report=term-missing -q
Remove-Item Env:RUN_POSTGRES_INTEGRATION
```

The Day 18 extensions are described in the next section. Day 19 adds a separate Compose deployment for local validation.

## Day 18 — Individual Customer Explainability, Batch Upload and Reporting

Day 18 extends the existing Streamlit dashboard without modifying the fitted models, historical datasets or FastAPI inference services. The dashboard now provides five workspaces: Customer Segmentation, Churn Risk Leaderboard, Sales & Revenue Trends, Individual Customer Explainability and Batch Customer Prediction.

### Individual customer search and explainability

- Search the complete configured historical snapshot by positive customer ID, independently of segmentation filters. Distinguish scored, unscored and unknown customers; reject invalid identifiers before database access.
- Display the stored prediction probability, class, 90-day CLV, country, behavioral segment, value tier, snapshot date and threshold. Verify prediction/model provenance before generating explanations.
- Reproduce the stored churn prediction using the existing fitted preprocessing and LightGBM model; generate all 60 transformed-feature SHAP contributions and display the top ten. SHAP contributions are in raw log-odds, not probability points or causal effects.
- Generate LIME explanations with the training-only reference population (3,656 customers), reversible compact feature encoding, 5,000 perturbations and ten feature contributions. The operational adapter supports scored historical customers across train, validation and test partitions without refitting the model.
- Compare top-feature overlap and direction agreement, aggregate country SHAP contributions for comparison, expose local fidelity and approximation error, and preserve the official classifier decision when LIME disagrees.
- Load the 5,224-row, 27-column historical feature dataset lazily. Cache feature retrieval for the configured 300-second TTL; keep explanation results session-local and clear them on customer/profile changes.

Supporting modules: `frontend/customer_service.py`, `frontend/customer_explanation_service.py`, `frontend/customer_lime_service.py` and `frontend/customer_workspace.py`.

Operational explanations are for the historical snapshot (September 1, 2011). A newly uploaded prediction that cannot be reproduced from the historical features is not eligible for these explanations. Explanations on test-partition examples do not constitute independent held-out model performance evaluation.

| Explanation verification | Result |
|---|---:|
| Individual SHAP verification customers | 9 |
| SHAP contributions in that verification | 540 |
| Maximum raw-score additivity error | 2.66e-15 |
| Maximum reconstructed probability error | 2.64e-16 |
| Individual LIME verification customers | 7 |
| Primary LIME perturbations | 35,000 |
| LIME class agreement | 6/7 (85.71%) |
| Mean top-ten feature overlap | 74.29% |
| Pooled direction agreement on comparable features | 49/52 (94.23%) |
| Mean local fidelity R² | 0.2930 |

For borderline customer 16305, the original model probability is 49.7566%, below the 50% threshold, while the LIME surrogate output is 55.7257%. The official Non-churn decision remains authoritative. Some local surrogates have very low fidelity; class agreement alone does not establish explanation quality. No causal or fairness claims follow from these results.

### CSV batch prediction workspace

The Streamlit uploader reuses the established `POST /predict/batch` endpoint, sending a multipart upload with field `file`. The existing CSV parser validates all 23 required fields (21 model inputs plus `customer_id` and `prediction_date`), with a 10 MiB upload limit and maximum 10,000 records. The backend performs inference and transactional persistence; the frontend does not implement a second prediction engine.

`frontend/batch_client.py` validates the input and reconciles the response schema, filename, ordered customer/date identities and prediction identifiers. `frontend/batch_workspace.py` requires explicit persistence confirmation and displays processed records, unique customers, churn/non-churn counts, churn rate, total predicted CLV across records and the prediction table. Repeated customer IDs and negative CLV are preserved. An identical file-content fingerprint is guarded within the current session, including uncertain outcomes. The client performs no automatic retries and does not follow redirects. A lost response can follow a successful commit; investigate the backend before resubmitting. Session-level protection is not server-side idempotency.

The isolated integration test exercised the actual FastAPI endpoint and fitted models using TestClient with a temporary PostgreSQL schema. Three prediction records for two synthetic customer IDs were committed to the isolated schema, and an invalid upload returned HTTP 422 without additional writes. The schema was removed and the public counts remained unchanged. This is not normal network or browser acceptance.

### Downloadable reports

`frontend/report_service.py` generates in-memory CSV and landscape PDF bytes from a verified batch response without new inference, HTTP requests or database writes. CSV includes all prediction fields, UTF-8 BOM, full numeric values and model experiment provenance; executable-looking text is escaped for spreadsheet safety. PDF includes business summary, prediction/customer IDs, snapshot date, risk, threshold, class and CLV, with 24 records per page. Full provenance is available in the CSV. PDF generation is explicit and prepared bytes are bound to the corresponding response; reruns and report failures do not resubmit the batch. No additional runtime dependencies were introduced.

### Local operation

With the existing `.demo` environment, local PostgreSQL configuration, populated historical database and fitted artifacts available, start the API and dashboard in separate PowerShell terminals from the project root:

```powershell
.\.demo\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
.\.demo\Scripts\Activate.ps1
python -m streamlit run frontend/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` for the dashboard and `http://127.0.0.1:8000/docs` for API documentation. Ordinary analytics views read PostgreSQL directly and do not need the FastAPI process. Batch scoring requires a running API. The batch client uses the configured API host and port and a 60-second request timeout. Successful uploads persist records; do not use the permanent historical database for synthetic browser trials. Normal network-based and browser upload/download acceptance must be verified against an isolated deployment environment.

### Day 18 performance measurements

Local service-level benchmarks used the existing Windows environment, Python 3.10.11, Streamlit 1.65.0 and Matplotlib 3.10.1.

| Measurement | Observed result |
|---|---:|
| Historical customer snapshot load (5,224 records) | 89.18 ms |
| Cold historical explanation feature load | 6.7168 s |
| Warm cache retrieval mean (10 reads) | 1.729 ms |
| Warm cache retrieval p95 | 2.106 ms |
| Cold-to-warm dataset retrieval ratio | 3,884.83× |
| Customer lookup mean (7 customers) | 14.53 ms |
| SHAP mean | 216.00 ms |
| LIME plus comparison mean | 386.76 ms |
| Combined explanation mean | 602.76 ms |
| Combined explanation p95 | 661.52 ms |
| Combined explanation maximum | 682.62 ms |

All seven benchmark explanations reproduced the stored model probabilities and classifications; all ten cache reads matched the source dataset. Timings exclude browser rendering; combined explanation timings exclude the initial feature load and customer lookup. Cache measurements used Streamlit's memory cache outside the normal runtime. Expiry was not exercised; seven-sample p95 is descriptive rather than a service-level guarantee. Day 17's initial full segmentation view target remains unverified.

| Report | Records | Pages | Generation time | Output size | Sampled RSS increase |
|---|---:|---:|---:|---:|---:|
| CSV | 1 | — | 3.66 ms | 293 B | 0.10 MiB |
| CSV | 100 | — | 6.81 ms | 9,736 B | 0.02 MiB |
| CSV | 1,000 | — | 24.87 ms | 97,293 B | 1.43 MiB |
| CSV | 10,000 | — | 146.77 ms | 981,103 B | 7.64 MiB |
| PDF | 1 | 1 | 0.093 s | 28,607 B | 1.28 MiB |
| PDF | 24 | 1 | 0.512 s | 33,943 B | 0.59 MiB |
| PDF | 25 | 2 | 0.556 s | 35,521 B | 0.04 MiB |
| PDF | 100 | 5 | 1.599 s | 50,775 B | 0.80 MiB |
| PDF | 1,000 | 42 | 15.103 s | 236,418 B | 3.66 MiB |

All nine report benchmark cases passed; the 10,000-record CSV round trip preserved 5,000 unique customers and 160 negative CLV records. PDF checks verified signatures and page counts, not complete text extraction. Each case ran once after warm-up with RSS sampled every 10 ms. Maximum 10,000-record PDF generation (417 pages) remains untested; CSV is the practical format for large exports. No report benchmark invoked inference or the database.

### Day 18 testing and integrity

| Permanent test module | Passed |
|---|---:|
| `test_customer_service.py` | 26 |
| `test_customer_explanation_service.py` | 27 |
| `test_customer_lime_service.py` | 19 |
| `test_customer_workspace.py` | 18 |
| `test_batch_client.py` | 18 |
| `test_batch_workspace.py` | 20 |
| `test_report_service.py` | 10 |
| New Day 18 tests | 138 |
| Combined frontend regression (including Day 17) | 228 |
| Full project regression | 5,132 |

The full regression completed in 1,870.92 seconds with zero failures and 957 warnings. Third-party deprecations and existing test-environment warnings remain documented. Ruff, compilation, dependency and Git whitespace checks passed.

| Coverage scope | Covered / statements | Statement coverage |
|---|---:|---:|
| Core source | 9,375 / 9,991 | 93.83% |
| FastAPI | 1,044 / 1,048 | 99.62% |
| Frontend | 1,026 / 1,058 | 96.98% |
| Combined | 11,445 / 12,097 | 94.61% |

The source coverage exceeds the 70% PRD requirement. Batch client, batch workspace and report service each achieved 100% statement coverage; this does not imply complete branch coverage or browser acceptance.

All 79 substantive dataset/model artifacts matched the original Day 17 SHA-256 baseline with no additions, removals or changes. Read-only database checks found 5,942 customers, 1,033,036 transactions, 5,224 segments and 5,224 predictions (1,049,426 total), zero orphan records, duplicate historical predictions, unmatched historical segments, invalid classifications or unexpected dates/horizons. Verification pools had zero checked-out connections. Counts and relational checks do not constitute a full database checksum.

Run the complete regression against the prepared local environment:

```powershell
$env:RUN_POSTGRES_INTEGRATION = "1"
python -m ruff check src api frontend tests
python -m compileall -q src api frontend tests
python -m pip check
python -m pytest tests --cov=src --cov=api --cov=frontend --cov-report=term-missing -q
Remove-Item Env:RUN_POSTGRES_INTEGRATION
```

### Remaining acceptance work

Day 18 local functionality and planned benchmarks are verified. Independent held-out churn and CLV evaluation, recommendation/preference outputs, initial full segmentation view under three seconds, actual browser batch uploads/downloads, cache expiry behavior, maximum PDF capacity and full clean-environment Docker deployment remain outstanding. The model selection remains provisional; no final PRD compliance claim is made.

## Local Docker deployment

Day 19 runs the application against a restored copy of the September 2011 snapshot. The Compose project is `customer-behavior-day19`. It uses a dedicated volume named `customer-behavior-day19_rehearsal_data`. The original PostgreSQL service stays on port 5432 with its own volume.

| Service | Local address | Verification |
|---|---|---|
| FastAPI | [API documentation](http://127.0.0.1:8001/docs) | [Health](http://127.0.0.1:8001/health) reports database connectivity and both models loaded |
| Streamlit | [Dashboard](http://127.0.0.1:8502) | [Health](http://127.0.0.1:8502/_stcore/health) returns HTTP 200 |
| Rehearsal PostgreSQL 15 | `127.0.0.1:5433` | Database `customer_behavior`, user `day19` |

Streamlit shares the API container's network namespace, so both web ports appear on the API container in Docker. Inside that namespace the batch client reaches FastAPI at `127.0.0.1:8000`. Keep this address in the API configuration. Both application containers run as UID and GID 10001 and mount `data/` and `models_artifacts/` read-only.

### Prepare and run

Use the repository root, Docker Desktop in Linux container mode, Docker Compose with health-check waiting support and a Python environment with PyYAML. Supply the original data, trained artifacts and verified custom-format PostgreSQL dump separately. A Git checkout alone cannot reproduce the populated deployment.

The launcher expects `CustomerBehavior_Backups/pre_docker_migration_20261216_232718.dump` beside the repository directory. For a different location, set `$env:DAY19_BACKUP` to the absolute path of the same verified dump in PowerShell. The launcher checks its pinned SHA-256 on both `check` and `start`. If the hash differs, verify the source of the dump before proceeding.

Build once and repeat after application or dependency changes. Skip the build when the verified image is already present.

```powershell
docker build --platform linux/amd64 -t customer-behavior-app:day19 -f Dockerfile .
```

Validate the local prerequisites, start services and check their status. Stop at any command error.

```powershell
python day19_launch.py check
python day19_launch.py start
python day19_launch.py status
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8502/_stcore/health
```

On first start, the launcher generates a password in the user's home directory under `.customer-behavior-day19-password`. Keep it private and retain it with the corresponding volume. If the file is lost, recover the original credential before restarting an existing database. Generating another password will not rotate the database credential.

The launcher checks the project, service and volume before restoring. It restores in one transaction only when the public schema has no tables. Existing public tables cause the restore to be skipped. A historical count mismatch stops startup without overwriting tables. Successful batch submissions persist predictions and can change those counts. Use a separate disposable backend for write trials.

Inspect recent logs or stop the rehearsal while retaining its volume.

```powershell
python day19_launch.py logs
python day19_launch.py stop
```

### Day 19 verification

The Windows regression run with PostgreSQL integration enabled passed 5,132 tests with zero skips and 94.61% statement coverage across `src`, `api` and `frontend`. The 957 warnings included dependency deprecations. Docker verification separately exercised service health, dashboard rendering, customer explanations and isolated batch processing. The batch check persisted three predictions for two customers, rejected invalid CSV with HTTP 422 and generated a three-row CSV and a PDF. A manual browser upload and download cycle remains open.

All 79 protected files matched the baseline. The permanent database contained 5,942 customers, 1,033,036 transactions, 5,224 segments and 5,224 predictions. Seven relational and prediction checks found zero issues. No connections remained checked out. Verification covered counts and selected relationships without a full database checksum.

### Dashboard performance

**Fresh sessions missed the three-second target.** In a local Edge run against the running stack, the measurement required four expected metrics, two drawn charts and a table canvas. This approximates view readiness. It excludes browser process startup and does not test concurrent users.

| Browser condition | Median view time | Under 3 seconds |
|---|---:|---:|
| Fresh context | 4.165 s | 0 of 5 |
| Normal reload | 2.320 s | 5 of 5 |
| Reload with browser cache disabled | 2.837 s | 4 of 5 |

Two separate six-pair experiments tested earlier loading of the Plotly and DataFrame modules. Early imports reduced the median view time from 4.122 to 3.449 seconds. Module preloading reduced it from 4.148 to 3.769 seconds. Both delayed metric visibility in every pair. The shipped dashboard retains its original loading behavior.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.10 |
| Data processing | Pandas, NumPy, OpenPyXL |
| Visualization | Matplotlib, Seaborn, Plotly |
| Frontend | Streamlit 1.65.0 |
| HTTP client | HTTPX |
| Reporting | Pandas CSV, Matplotlib PDF |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Deep learning | PyTorch |
| Explainability | SHAP 0.46.0, LIME 0.2.0.1 |
| Model persistence | Joblib, PyTorch state dictionaries |
| Experiment tracking | Structured CSV logs and JSON metadata |
| Backend | FastAPI, Pydantic, SQLAlchemy, Psycopg |
| Database | PostgreSQL 15 |
| Local deployment | Docker Desktop and Docker Compose |
| Configuration | YAML |
| Exploration | Jupyter Notebook |
| Testing | Pytest, pytest-cov |
| Code quality | Ruff |
| Version control | Git and GitHub |

FastAPI, Pydantic, SQLAlchemy, Psycopg and PostgreSQL 15 are implemented for backend serving. The original Compose file runs PostgreSQL. The Day 19 Compose file runs the API, dashboard and a separate PostgreSQL copy.

## Installation

Clone the repository and open its root directory. Replace the repository URL placeholder with the actual Git repository URL.

```powershell
git clone <repository-url>
cd customer-behavior-prediction
python -m venv .demo
.\.demo\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Development and testing have been performed using Python 3.10.11 on Windows with CPU-based PyTorch.

On Linux or macOS, activate the virtual environment using:

```bash
source .demo/bin/activate
```

Windows uses pywinpty and the standard XGBoost package. The tested Linux image uses xgboost-cpu and CPU-only PyTorch.

## Dataset Setup

Download the [Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository.

Place the Excel workbook at:

```text
data/raw/online_retail_II.xlsx
```

The workbook must contain both worksheets:

- Year 2009-2010
- Year 2010-2011

Manual download is used because the automated UCI import was unavailable during development.

Raw datasets, generated datasets and trained model artifacts are excluded from Git.

## Data Preparation

Execute the following commands from the repository root:

```powershell
python -m src.data.pipeline
python -m src.features.pipeline
```

The first command cleans and validates the historical transactions. The second generates customer features and future prediction targets.

Expected processed outputs for the original dataset and configuration:

| File | Rows | Columns |
|---|---:|---:|
| data/processed/customer_features.csv | 5,224 | 11 |
| data/processed/advanced_customer_features.csv | 5,224 | 22 |
| data/processed/customer_targets.csv | 5,224 | 6 |

The configured prediction cutoff is September 1, 2011, with a 90-day future observation window.

## LSTM Model Artifacts

The official purchase timing experiment produces six artifacts under:

```text
models_artifacts/lstm/
```

| Artifact | Purpose |
|---|---|
| lstm_purchase_timing.pt | Trained model weights |
| lstm_preprocessor.joblib | Fitted sequence preprocessor |
| lstm_metadata.json | Architecture, metrics and experiment metadata |
| lstm_experiments.csv | Structured experiment records |
| lstm_training_history.csv | Epoch-level training measurements |
| lstm_learning_curves.png | Training and validation visualization |

The LSTM pipeline uses temporary staging, destination validation, exclusive publication, rollback on failure and historical artifact protection.

All 335 official validation predictions were reproduced after restoring the saved model and preprocessor.

Existing official artifacts must not be overwritten during testing.

## Autoencoder Model Artifacts

After preparing the historical features and existing customer split manifest, execute the official pipeline once:

```powershell
python -m src.models.autoencoder_pipeline
```

The pipeline publishes eight artifacts under `models_artifacts/autoencoder/`:

| Artifact | Purpose |
|---|---|
| autoencoder_anomaly.pt | Best-checkpoint model weights |
| autoencoder_preprocessor.joblib | Fitted behavioral feature preprocessor |
| autoencoder_metadata.json | Model, training and threshold metadata |
| autoencoder_experiments.csv | Structured experiment record |
| autoencoder_training_history.csv | Epoch-level measurements |
| autoencoder_learning_curves.png | Training and validation loss visualization |
| validation_anomaly_scores.csv | Ranked validation customer scores and feature contributions |
| reconstruction_error_distribution.png | Error distribution and anomaly threshold |

The pipeline stages artifacts, verifies restored predictions and preprocessing, publishes without overwriting existing outputs and protects historical files with SHA-256 checks. Hard-link publication requires filesystem support and is not crash-atomic. Load Joblib artifacts only from trusted sources.

## SHAP Explainability Artifacts

After generating the required historical features, split manifest, trained LightGBM artifact and provisional churn model selection metadata, execute the official pipeline once:

```powershell
python -m src.explainability.shap_pipeline
```

The pipeline publishes nine artifacts under `models_artifacts/explainability/shap/`:

| Artifact | Purpose |
|---|---|
| shap_metadata.json | Model identity, dataset identity, settings and explanation statistics |
| shap_global_importance.csv | Ranked importance and contribution statistics for all 60 features |
| shap_summary.png | Global SHAP contribution distribution |
| shap_importance.png | Global mean absolute SHAP importance |
| shap_customer_values.csv | All 47,040 local feature contributions |
| shap_representative_customers.csv | Three representative customers and reconstructed probabilities |
| shap_low_risk_force.html | Interactive low-risk explanation |
| shap_high_risk_force.html | Interactive high-risk explanation |
| shap_borderline_force.html | Interactive borderline explanation |

The pipeline uses the existing fitted preprocessing and model without retraining. It operates on the validation partition only and does not evaluate the reserved test partition. It verifies CSV and JSON restoration, numerical reconstruction, model SHA-256 identity, exclusive publication, rollback and staging cleanup.

All nine official artifacts were independently restored and verified. Existing official outputs are protected against overwrite. Hard-link publication requires filesystem support and is not crash-atomic.

Open the PNG files in an image viewer and the HTML force plots in a browser. The force plots have been visually inspected; interactive hover behavior remains unverified.

## Day 15 Explainability Artifacts

After preparing the historical features, split manifest, fitted LightGBM artifact and provisional selection metadata, and completing the SHAP milestone, execute once:

```powershell
python -m src.explainability.explanation_pipeline
```

The seven official outputs are relative to `models_artifacts/explainability/`:

| Artifact | Purpose |
|---|---|
| lime/lime_explanations.csv | 30 local contribution records |
| lime/shap_lime_comparison.csv | 36 comparison records |
| lime/lime_metadata.json | Model identity, settings and comparison statistics |
| pdp/pdp_values.csv | 150 verified grid records |
| pdp/partial_dependence.png | Three partial dependence plots |
| pdp/pdp_metadata.json | Model identity, settings and verification statistics |
| business/business_explanations.json | Three representative customer summaries |

The pipeline uses existing fitted model artifacts and validation data without retraining or reserved-test evaluation. LIME uses training data for its reference distribution. It validates serialized outputs and the model SHA-256, stages files, publishes using exclusive hard links and rolls back published files on handled failures. Hard-link publication requires filesystem support and is not crash-atomic. Existing official outputs must not be overwritten. All seven outputs passed final artifact verification, including the borderline disagreement and overwrite rejection; all 70 protected files were unchanged during final verification and regression. The PDP image passed artifact validation; separate visual inspection has not been recorded.

## Configuration Performance Optimization

Profiling identified repeated YAML parsing as the primary training bottleneck. The shared configuration loader now uses an eight-entry content-based LRU cache and returns independent deep copies. File contents are still read on each request to detect changes.

| Two-epoch benchmark metric | Before | After |
|---|---:|---:|
| Average epoch time (baseline first epoch versus optimized two-epoch mean) | 14.2154 s | 0.3786 s |
| YAML parses per epoch after warm-up | 292 | 0 |

The measured speedup was 37.55×, with 97.34% lower epoch time and equivalent training and validation losses for the two benchmark epochs. This benchmark is not a guarantee of identical speedup across other modules or full training runs.

## Automated Testing

The project includes unit tests and integration tests covering data processing, feature engineering, machine learning, deep learning, model persistence, SHAP and LIME explainability, partial dependence, business summaries and artifact integrity.

```powershell
python -m ruff check .
python -m pip check
python -m compileall -q src api frontend tests
python -m pytest tests --collect-only -q
python -m pytest tests -v --cov=src --cov=api --cov=frontend --cov-report=term-missing
```

Some integration tests require the original dataset, generated features, split manifest or previously trained artifacts. A fresh clone must prepare the required inputs before executing the complete regression suite.

### Verified Testing Milestones

| Milestone | Tests Passed | Reported Coverage |
|---|---:|---:|
| Week 1 | 189 | 94% |
| Week 2 | 716 | 94% |
| Day 11 | 1,297 | 93.72% |
| Day 12 | 1,983 | 93.40% |
| Day 13 | 2,576 | 93.57% |
| Day 14 | 2,869 | 93.48% |
| Day 15 | 3,698 | 93.94% (src) |
| Day 16 full regression | 4,768 | 94.50% (src + api) |
| Day 16 additional latency verification | 1 | Separate targeted run |
| Day 17 dashboard suite | 90 | 98.36% (frontend) |
| Day 17 full regression | 4,994 | 94.57% (src + api + frontend) |
| Day 18 frontend regression | 228 | 96.98% (frontend) |
| Day 18 full regression | 5,132 | 94.61% (src + api + frontend) |
| Day 19 full regression with PostgreSQL enabled | 5,132 | 94.61% (src + api + frontend) |

Historical Day 15 verification:

- 3,698 tests passed in 1,454.52 seconds; zero failures and exit code 0.
- 93.94% measured statement coverage (9,076 of 9,661 statements; pytest rounds to 94%).
- Eight Day 15 modules: 96.49% combined statement coverage (1,429 of 1,481 statements).
- Business explanations: 100%; explanation pipeline: 96.77%.
- All 70 protected files preserved, with zero hash or inventory changes.
- Configuration loader statement coverage: 100%.
- 933 non-blocking warnings, including 909 SHAP/NumPy deprecation warnings.
- Ruff, compilation, dependency and Git diff checks passed before the final test correction; targeted static checks also passed after correction.
- An outdated fixed artifact-count assertion was corrected to retain the minimum baseline and verify the captured inventory dynamically.

The measured coverage exceeds the PRD requirement of 70%. Coverage applies to modules included in the coverage report and does not represent verification of future, unimplemented components.

## Jupyter Notebooks

The project includes:

- `01_eda.ipynb` — Exploratory data analysis.
- `02_feature_engineering.ipynb` — Customer feature and target analysis.
- `03_model_experiments.ipynb` — Classical model evaluation and comparison.

After generating the required datasets and model artifacts, notebooks can be executed using Jupyter.

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_eda.ipynb

python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_feature_engineering.ipynb

python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/03_model_experiments.ipynb
```

All three notebooks were previously executed successfully. Their import-related linting issues have been corrected, but notebook execution after the latest linting corrections remains to be verified.

## Project Structure

```text
customer-behavior-prediction/
|-- config/
|   `-- config.yaml
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|-- notebooks/
|   |-- 01_eda.ipynb
|   |-- 02_feature_engineering.ipynb
|   `-- 03_model_experiments.ipynb
|-- src/
|   |-- data/
|   |-- features/
|   |-- models/
|   |-- segmentation/
|   |-- explainability/
|   `-- utils/
|-- api/
|   |-- routers/
|   |-- schemas/
|   |-- services/
|   |-- main.py
|   |-- database.py
|   |-- models.py
|   |-- model_registry.py
|   `-- settings.py
|-- frontend/
|   |-- dashboard.py
|   |-- data_service.py
|   |-- customer_service.py
|   |-- customer_explanation_service.py
|   |-- customer_lime_service.py
|   |-- customer_workspace.py
|   |-- batch_client.py
|   |-- batch_workspace.py
|   `-- report_service.py
|-- models_artifacts/
|-- docs/
|-- tests/
|-- docker-compose.yml
|-- Dockerfile
|-- .dockerignore
|-- compose.day19.yaml
|-- day19_launch.py
|-- .env.example
|-- requirements.txt
|-- .gitignore
`-- README.md
```

Individual customer explainability, dashboard batch upload and reporting are implemented. Day 19 verifies the local container stack. Recommendation outputs remain pending.

## Challenges and Engineering Solutions

| Challenge | Solution |
|---|---|
| Missing customer identifiers | Separate customer-level and product-level processing |
| Returns and invalid transactions | Explicit transaction classification and validation |
| Temporal data leakage | Strict historical cutoff and future target isolation |
| Inconsistent product descriptions | Historical product description recovery |
| High-dimensional customer features | Controlled encoding and fitted preprocessing |
| Class imbalance | Stratified splitting and model-specific handling |
| Variable purchase sequence lengths | Padding and packed LSTM sequences |
| Neural network overfitting | Dropout, early stopping and best-weight restoration |
| Experiment reproducibility | Fixed random seeds and deterministic execution |
| Accidental artifact modification | SHA-256 verification and protected publication |
| Partial artifact publication | Temporary staging and rollback |
| Repeated YAML parsing | Profile-guided content-based caching with mutation isolation |
| Unusual customer behavior | Autoencoder reconstruction error and validation percentile threshold |
| SHAP output format differences | Normalize binary-class contributions and verify raw-score additivity |
| Cross-platform CSV integer types | Explicit int64 normalization and strict round-trip verification |
| Invalid LIME country perturbations | Reversible compact categorical encoding |
| Explanation disagreement | Preserve classifier decision and report local surrogate limitations |
| Growing artifact inventory | Dynamic inventory and SHA-256 consistency checks |
| Regression failures | Automated unit and integration testing |
| Dashboard cold-start overhead | Profile-guided Graph Objects optimization and deferred Plotly Express imports |
| Historical dashboard data consistency | Atomic import, persisted predictions, read-only queries and reconciliation |
| Individual explanation loading cost | Lazy feature loading with cached historical data |
| Stale explanations and reports | Session-local results tied to the corresponding prediction profile or response |
| Batch transport uncertainty | No automatic retries; session-local content fingerprint guard |
| Spreadsheet formula injection | Escape potentially executable CSV text fields while preserving numeric values |

## Current Limitations

- Batch duplicate prevention is session-local, not server-side idempotency; uncertain outcomes require reconciliation before retry.
- The 300-second feature cache expiry, actual browser batch uploads/downloads and maximum-size PDF generation remain unverified.
- The historical explanation workspace cannot explain arbitrary uploaded feature rows that do not reproduce the original stored prediction.

- The dataset represents historical transactions from 2009 to 2011 and may not reflect current purchasing behavior.
- Evaluation uses a single historical prediction cutoff and customer-level partitions; future temporal generalization has not been independently established.
- Discount sensitivity is estimated from historical price variation rather than verified promotional discounts.
- Product category assignments use heuristic rules and have not been independently validated.
- The CLV target represents 90-day net spending rather than unrestricted lifetime value.
- Churn and CLV model selection remains provisional until independent test evaluation.
- LSTM timing predictions are conditional on purchasing within the prediction horizon.
- The LSTM's approximately 20-day MAE and modest R² limit its suitability for exact purchase-date forecasting.
- The LSTM pipeline has 77% statement coverage, below the internal module target of 80%.
- Some integration tests depend on locally generated datasets and trained artifacts.
- Notebook execution after the latest linting corrections remains unverified.
- Matplotlib deprecation, CPU core detection and invalid-date test warnings remain non-blocking.
- Autoencoder anomaly candidates require manual review; reconstruction error is not proof of fraud or causal attribution.
- Autoencoder threshold calibration and checkpoint selection share the validation partition.
- Configuration caching still incurs file reading and deep-copy overhead.
- SHAP explains the fitted model rather than establishing causal relationships.
- Engagement score incorporates RFM information, so its attribution overlaps with individual behavioral predictors.
- Zero country-feature attribution in the evaluated explanations does not establish fairness.
- Offline SHAP evaluation uses the validation partition and provisional model. Day 18 operational examples include test-partition customers, but independent held-out performance evaluation remains outstanding.
- Force plot probability labels are rounded; the borderline customer is below the threshold despite displaying 0.50.
- Interactive force plot hover behavior remains unverified.
- SHAP/NumPy deprecation and LightGBM output-format warnings remain non-blocking.
- LIME fidelity varies across offline representatives and Day 18 operational examples; the borderline surrogate disagrees with the classifier. Perturbations may create unrealistic correlated feature combinations. The configured sample-around-instance option may have limited effect with discretization enabled.
- PDP is calculated in transformed feature space; correlated and derived features limit interpretation. Neither PDP nor LIME establishes causality.
- Persisted offline business summaries remain limited to three representatives. Day 18 supports on-demand explanations for scored historical customers whose original predictions can be reproduced; it does not explain arbitrary uploaded feature rows.
- The seasonal concentration index is displayed as a percentage in business summaries; it is a concentration measure, not a seasonal purchase share. Probability calibration has not been established.
- Full clean-clone reproduction of all model training commands and platform-specific dependencies remains to be finalized.
- Recommendation and preference outputs, clean-machine deployment and browser upload/download acceptance remain outstanding.
- The Day 17 initial full segmentation view performance requirement remains outstanding; cached performance is strong but does not establish cold-load compliance.
- Historical moving-average revenue forecasts lack independent accuracy evaluation, seasonality modeling and prediction intervals.
- Churn-risk priority scores and predicted value tiers support prioritization but do not establish causal retention effects or calibrated financial losses.
- API serving currently covers churn and 90-day CLV predictions; other model outputs are not exposed through these prediction endpoints.
- Local TestClient benchmarks exclude external network latency, cold starts and concurrent-user load. The 10 MiB upload limit is enforced by the application; multipart parsing may occur before endpoint-level size checks.
- PostgreSQL integration requires a running local database and existing serving artifacts.

## Development Roadmap

| Milestone | Status |
|---|---|
| Data acquisition and validation | Completed |
| Data cleaning and EDA | Completed |
| Customer feature engineering | Completed |
| Classical churn prediction | Completed |
| CLV regression | Completed |
| Customer segmentation | Completed |
| ANN churn prediction | Completed |
| LSTM purchase timing | Implemented and tested |
| Autoencoder anomaly detection | Implemented and tested |
| SHAP explainability | Implemented and tested |
| LIME and partial dependence plots | Implemented and tested |
| SHAP–LIME comparison and business explanations | Implemented and tested |
| Product recommendation and preference outputs | Pending |
| FastAPI and PostgreSQL integration | Implemented and tested |
| Streamlit analytics dashboard (Day 17) | Implemented and tested; initial-load acceptance outstanding |
| Customer search, individual SHAP/LIME, dashboard batch upload and PDF/CSV exports (Day 18) | Implemented and tested locally; browser acceptance outstanding |
| Docker Compose deployment (Day 19) | Verified locally with an isolated database copy. Fresh-load target remains open. |
| Technical report, diagrams and API guide | Available for review |
| Recorded walkthrough | Completed and available separately |
| Final handover review | Pending |

## Dataset Attribution

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.

https://doi.org/10.24432/C5CG6D

Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0).
