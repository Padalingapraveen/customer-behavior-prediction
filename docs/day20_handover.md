# Customer Behavior Prediction Platform
## Handover review · Day 20

The deployment at `fffa48a` supports historical customer review, churn scoring and 90-day net spending estimates. Marketing can use the ranked list to select customers for further review. A score does not establish that outreach will change a customer's behavior.

[Architecture](architecture.png) · [Physical ER diagram](er.png) · [Dashboard workflow](workflow.png) · [API and walkthrough](day20_demo.md)

### How to read the diagrams

The architecture separates historical processing from serving. Host ports 8001 and 8502 share the API network namespace. PostgreSQL on 5433 uses a dedicated rehearsal volume. The workflow covers customer review and batch submission.

A transaction can lack a customer ID. Each segment and prediction requires a customer. Only the segments table enforces one row per customer and prediction date. For the snapshot, the dashboard ranks predictions by descending creation time and prediction ID, then joins the latest score to its segment by customer and date. This is a query rule, not a foreign key between predictions and segments.

### What the snapshot shows

At the 1 September 2011 cutoff, 5,224 of 5,942 customers had scores. Of those scored, 3,344 (64.01%) reached the 0.50 churn threshold. The remaining 718 customers have no historical score. Treat them separately from the 1,880 predicted non-churn customers.

| Segment | Scored | Predicted churn | Rate |
|---|---:|---:|---:|
| High-Value Active Customers | 2,566 | 909 | 35.42% |
| Dormant Low-Value Customers | 2,412 | 2,262 | 93.78% |
| Recent Declining Buyers | 179 | 111 | 62.01% |
| High-Return Customers | 67 | 62 | 92.54% |

The dormant segment accounts for the most predicted churn. The 909 high-value active customers above threshold are a smaller group for a controlled retention pilot. Evaluate incremental benefit with a comparison group. Segment labels describe past behavior, while value tiers rank predicted future spending.

### Model selection evidence

The [technical report](Customer_Behavior_Report.pdf) ranks seven models by validation ROC-AUC. The six classical runs match their saved comparison logs. At the 0.50 threshold, XGBoost flagged all 784 customers, including 335 false positives. Its 100% recall would leave the entire cohort on the outreach list.

Review the [churn scores and confusion counts](evaluation/churn.csv), [CLV scores](evaluation/clv.csv), [cluster comparisons](evaluation/segments.csv) and [training histories](evaluation/loss.csv). The second CLV run has no algorithm name in its exported parameters. Identify it by experiment ID.

Run `python docs/evaluation/build_tables.py` from the project root to regenerate the four tables from local logs in `models_artifacts`. Alternatively, supply a directory containing the extracted Step 404 logs as the first argument. The script overwrites only the four derived CSVs.

| Rank | Churn model | Validation ROC-AUC |
|---:|---|---:|
| 1 | LightGBM | 0.8103 |
| 2 | Random Forest | 0.8068 |
| 3 | Logistic Regression | 0.8043 |
| 4 | Neural network | 0.8024 |
| 5 | K-nearest neighbors | 0.8017 |
| 6 | XGBoost | 0.7983 |
| 7 | Decision Tree | 0.7885 |

LightGBM leads Random Forest by 0.0035 AUC on validation. It achieved 75.26% accuracy, 75.45% precision, 84.19% recall and 79.58% F1. Its mean cross-validation AUC was 0.7978. Retain it provisionally given its ranking and recall. The small gap alone does not demonstrate a reliable advantage.

Extra Trees achieved validation MAE £465.33, RMSE £2,993.83 and R² 0.6607 for 90-day spending. Mean cross-validation R² was 0.5067. The gap between RMSE and MAE warrants reviewing large errors before using the estimates for budgeting.

K-Means produced four segments with silhouette 0.3686 and Davies–Bouldin 1.0001. LSTM validation MAE was 20.02 days versus 22.40 for the mean baseline. Its R² of 0.1409 supports cautious use. The autoencoder flagged 40 of 784 validation customers at a calibrated reconstruction threshold of 0.48840578. Without labels, the 5.10% flag rate cannot establish fraud detection accuracy.

### Acceptance evidence and limits

| Requirement | Evidence and next decision |
|---|---|
| Held-out AUC ≥ 0.80, recall ≥ 0.70 and CLV R² ≥ 0.60 | Independent evaluation remains open. Document previous operational use of split customers. Freeze choices and review split integrity before any final label-based evaluation. |
| Single prediction p95 below 400 ms | Local TestClient p95 was 39.33 ms across 100 measured requests. A deployed prediction endpoint benchmark remains open. |
| Full segment view below 3 s | Fresh Edge median 4.165 s, 0/5 below target. Reload median 2.320 s, 5/5 below target. The indicator checks metrics, charts and table canvas. |
| One-command raw-to-feature generation | The README uses separate data and feature commands. Verify a single entry point in a disposable workspace before claiming compliance. |
| Deployment from a clean machine | Verified locally with a prebuilt image, original artifacts and trusted dump. A clean checkout alone is insufficient. |
| Source coverage ≥ 70% | Day 19 measured 93.83% for src and 94.61% combined. The full Windows run passed 5,132 tests with zero skips. |
| Integrity | All 79 protected artifacts matched. Counts and seven relational checks passed. These checks cannot establish byte-for-byte database equality. |

The two experimental loading strategies delayed the four metrics in all six paired trials each. Retain the original dashboard. Future work includes profiling browser execution, testing the browser batch flow in a disposable backend, independent evaluation, recommendation outputs and a clean-machine reproduction.

### Submission checklist

- The read-only rehearsal check verified 42 columns, four primary keys, three foreign keys and one uniqueness constraint. The ER diagram shows these relationships.
- Pages 3–6 of the report cover model comparisons and curves from 141 logged epochs. Pages 12–14 contain the mathematics appendix.
- The [OpenAPI contract](openapi.json) was captured from the rehearsal API. Record the walkthrough.
- Review remaining limitations with the receiving engineer. Keep credentials, dumps, customer rows and model binaries out of Git.
