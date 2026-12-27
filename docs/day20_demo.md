# API quick reference and walkthrough

## Start the rehearsal

Use the Day 19 README for the trusted backup, mounted artifacts and image build. From the project root run `python day19_launch.py check`, then `python day19_launch.py status`. If stopped, use `python day19_launch.py start`. The rehearsal uses port 5433. Leave the original database on 5432 untouched.

| Local service | Purpose |
|---|---|
| [Dashboard](http://127.0.0.1:8502) | Historical analytics and batch workspace |
| [Swagger UI](http://127.0.0.1:8001/docs) | Inspect request and response schemas |
| [OpenAPI](http://127.0.0.1:8001/openapi.json) | Machine-readable contract |
| [ReDoc](http://127.0.0.1:8001/redoc) | Endpoint reference |

## API behavior

| Method and path | Inputs and outputs | Persistence |
|---|---|---|
| GET /health | Database and model readiness | Read only |
| GET /models/metadata | Model provenance and feature metadata | Read only |
| POST /predict | JSON with customer ID, date and 21 serving features. Returns churn and CLV results. | Saves a prediction |
| POST /predict/batch | Multipart field `file` with 23-column UTF-8 CSV. Results preserve row order. | Saves accepted rows atomically |

The batch limits are 10,000 rows and 10 MiB. Check the live schema for exact fields. A repeated ID can produce multiple predictions. The record-level CLV total includes each row. For an invalid CSV (422) or configured limit violation (413), correct the input. For inference errors (500), persistence errors (503) or timeouts, reconcile the outcome before resubmitting.

Read-only smoke checks in PowerShell

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8001/models/metadata
```

## Suggested five-minute recording

| Time | Show | Explain |
|---|---|---|
| 0:00–0:35 | Architecture and healthy services | The rehearsal uses its own database volume and read-only artifact mounts. |
| 0:35–1:15 | Customer segmentation, filter and reset | Show 5,224 scores, 64.01% predicted churn and £482.51 mean predicted CLV. These summarize the historical snapshot. |
| 1:15–1:45 | Churn leaderboard | Explain the value tier and risk ranking. A high score is a reason to review a customer. |
| 1:45–2:45 | Search 14096, then 16305 | Explain the difference between historic segments and future value. Show signed SHAP contributions. For 16305 the LIME surrogate crossed the threshold while the classifier stayed below it. The stored decision stands. |
| 2:45–3:15 | Revenue trends | Distinguish observed net sales from the moving-average projection. |
| 3:15–4:10 | Swagger and batch workspace | Show the upload contract and confirmation guard. Demonstrate exports from an existing isolated example. Only perform a live write on a disposable backend. |
| 4:10–5:00 | Regression and limits | Report coverage and the fresh-load miss. Identify pending independent evaluation and clean-machine verification. |

Record the application window with secrets and unrelated personal details hidden. Label prerecorded examples clearly. An exported sample does not verify a live browser upload/download cycle.

## Captured API contract

[OpenAPI 3.1.0](openapi.json) describes application version 1.0.0. The read-only check confirmed all four routes. It did not invoke either prediction endpoint.

| Method | Route | Documented responses |
|---|---|---|
| GET | `/health` | 200, 503 |
| GET | `/models/metadata` | 200, 503 |
| POST | `/predict` | 200, 422, 500, 503 |
| POST | `/predict/batch` | 200, 413, 422, 500, 503 |
