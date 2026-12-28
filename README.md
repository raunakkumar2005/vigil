# Vigil

Vigil is a payment fraud detection project. A calibrated scorer is trained on Kaggle using the labelled IEEE-CIS Fraud Detection data. A FastAPI service scores transactions with it, stores every decision in PostgreSQL and queues uncertain cases for review. Analysts work the queue in a live React dashboard. A simulator replays the held-out transactions through the API in time order.

**Live demo:** [vigil-rh7o.onrender.com](https://vigil-rh7o.onrender.com) (the first load can take two to three minutes while the free service wakes up)

![Live feed of scored payments](images/live-feed.png)

| Review queue | Case detail |
| --- | --- |
| ![Pending cases ordered by expected loss](images/review-queue.png) | ![Payment details, risk reasons and analyst decision](images/case-detail.png) |
| **Performance** | **Policy** |
| ![Precision-recall curve for a labelled replay](images/performance.png) | ![Threshold preview with expected costs](images/policy.png) |

*Screenshots from a local replay of 1,000 held-out transactions.*

## Run on Kaggle

1. In Kaggle, accept the IEEE-CIS Fraud Detection competition rules and attach the competition data to your notebook.
2. Import [vigil_training.ipynb](vigil_training.ipynb). Upload the repository's [vigil](vigil/) directory as part of a private Kaggle Dataset. Attach that source dataset and preserve the `vigil/features.py` path inside it. The setup cell locates the competition CSVs and package under `/kaggle/input`. Set `DATA_DIR` and `SOURCE_ROOT` in that cell if you need to select them explicitly.
3. Select **None** for the accelerator and run all cells. The notebook uses pandas, NumPy, SciPy, scikit-learn, LightGBM, PyTorch, joblib, and threadpoolctl. It reads selected columns from `train_transaction.csv` and `train_identity.csv`, uses sparse logistic regression inputs, and trains the network in CPU minibatches.
4. Download `vigil_artifacts` from the notebook output. Validation comparison and final holdout metrics come from this run.

## Evaluation protocol

Transactions are ordered by `TransactionDT` and split 70%/15%/15% by row count, moving any cutoff ties into the later window. All three models share training-fitted preprocessing. Three successive validation windows fit Platt calibration, optimize approve/review/block thresholds, and select the model by realized cost. The latest window reports average precision, recall at or below 1% FPR, 15-bin expected calibration error, and total fraud cost for the selected model.

The default cost scenario charges the full transaction amount for approved fraud, 5 currency units for review, and 25 for blocking a legitimate payment. Reviewed fraud is assumed to be intercepted. The notebook records these assumptions, realized action counts, and the approve-all cost in the metrics.

## Scoring bundle

| File | Contents |
| --- | --- |
| `manifest.json` | Model family, artifact format version, model filename, and runtime package versions |
| `model.joblib`, `model.txt`, or `model.pt` | Selected logistic regression, LightGBM, or PyTorch model |
| `preprocessing.joblib` | Fitted category vocabularies, imputations, and scaling |
| `features.json` | Ordered feature lists, required raw fields, and history window |
| `calibration.json` | Platt calibration coefficients |
| `thresholds.json` | Inclusive lower bounds for review and block, with block taking precedence |
| `metrics.json` | Actual model-selection and holdout metrics, cutoffs, and cost assumptions |

The API can load the trusted bundle with `ArtifactScorer` and pass raw transactions through the same `CardHistory` instance in nondecreasing `TransactionDT` order.

```python
import pandas as pd

from vigil.artifacts import ArtifactScorer
from vigil.features import CardHistory

scorer = ArtifactScorer("vigil_artifacts")
history = CardHistory()
rows = pd.DataFrame([{"TransactionDT": 7200, "TransactionAmt": 49.00, "card1": 1234}])
scored = scorer.score(rows, history)
```

Keep one history per stream and supply prior observations to warm it before a replay starts. The notebook's holdout evaluation carries history from the preceding windows. With an empty history, scoring starts with zero prior observations. The raw time field is elapsed seconds on the shared transaction clock. Missing optional attributes are supported. The card history key is a proxy formed from `card1`, `card2`, `card3`, and `card5`; observations from the current second are excluded even across scoring calls.

Dataset CSVs and generated artifacts are ignored by Git. To deploy from GitHub, add the scoring bundle explicitly with `git add -f artifacts`.

## Run the API

Put the notebook output in `artifacts/`, then start PostgreSQL, the API and the dashboard:

```
docker compose up --build
```

Open http://localhost:8000 and sign in as `analyst` / `vigil-analyst` or `admin` / `vigil-admin`. The interactive API documentation is at http://localhost:8000/docs. Migrations run when the container starts. These default credentials are for local use, so both ports accept connections from this computer only.

Scoring requires the `X-API-Key` header, which is `vigil-local-key` locally. Dashboard endpoints require a signed-in session. After 10 failed sign-ins to an account, a client is blocked from it for 15 minutes. Failures are counted in memory by each API process.

| Endpoint | Purpose |
| --- | --- |
| `POST /transactions/score` | Score a transaction, store it and return approve, review or block |
| `POST /session`, `DELETE /session` | Sign in and out |
| `GET /transactions` | Latest scores and decision counts |
| `GET /transactions/{id}` | Stored input, decision, risk reasons and review |
| `GET /transactions/{id}/history` | Earlier payments on the same card in the preceding hour |
| `GET /reviews` | Pending cases by highest expected loss, or `?status=resolved` |
| `POST /reviews/{id}/resolve` | Record `fraud` or `legitimate` for a pending case, once |
| `GET /model` | Active model version, thresholds and training metrics |
| `GET /performance` | Held-out metrics and the latest replay report |
| `POST /policy/preview`, `GET /models` | Threshold preview and model versions, for the admin only |
| `GET /health` | API and database check |

```
curl -X POST localhost:8000/transactions/score -H "X-API-Key: vigil-local-key" -H "Content-Type: application/json" -d '{"TransactionID": 1, "TransactionDT": 7200, "TransactionAmt": 49.0, "card1": 1234}'
```

- **Card history** is counted in PostgreSQL with the same window as `CardHistory`, so it survives restarts and is shared between workers. Concurrent transactions on one card are scored one at a time.
- **Retries are safe.** Repeating a request returns the stored result. Reusing an ID with different contents returns 409.
- **Model versions** are hashes of the scoring files. Each transaction records the version that scored it.
- **Labels are rejected.** The request accepts only the raw fields used in training.

## Replay held-out transactions

Download `train_transaction.csv` and `train_identity.csv` into `data/`, which Git ignores. With the API running, set `VIGIL_API_KEY` to its scoring key. In PowerShell:

```
python -m venv .venv
.venv/Scripts/activate        # On Linux or macOS: source .venv/bin/activate
$env:VIGIL_API_KEY = "vigil-local-key"        # On Linux or macOS: export VIGIL_API_KEY=vigil-local-key
pip install -r requirements-dev.txt
python -m simulator.replay --limit 1000
python -m simulator.replay --speed 600
```

`--speed` is dataset seconds per real second. Without it, transactions are sent as fast as the API answers. The hour before the test window is sent first to fill the card history. Those rows are stored and can enter the review queue, but are excluded from the reported metrics. Labels stay in the simulator. A full replay prints its metrics beside the notebook's test metrics. Use `--api` to target a deployed server.

## Tests

The tests train a small model on synthetic data, so they need neither the dataset nor the real artifacts. They erase their database, whose name must end in `_test`.

```
docker compose up -d db
docker compose exec db createdb -U vigil vigil_test
pytest
```

Set `TEST_DATABASE_URL` to use another server.

## Deploy for free on Render and Neon

[render.yaml](render.yaml) describes one free Render web service. The database is on Neon because Render's free PostgreSQL expires after 30 days.

1. Create a Neon project in the Singapore region, or change `region` in `render.yaml` to match yours. Copy the direct connection string, with connection pooling turned off.
2. Commit the project together with the model bundle, and push it to GitHub:

   ```
   git add .
   git add -f artifacts
   git commit -m "Vigil fraud detection platform"
   ```

3. In Render, choose **New > Blueprint**, select the repository and paste the Neon connection string as `DATABASE_URL`.
4. Find the generated passwords and API key on the service's **Environment** page.

The free service sleeps after 15 minutes without traffic, and the next request can take two to three minutes. It has 0.1 CPU, so use short replays there and run full replays locally.

## Deploy on your own server

[compose.prod.yaml](compose.prod.yaml) adds HTTPS through Caddy, requires real secrets and closes the direct API and database ports. Point a domain at the server, open ports 80 and 443, and make sure `artifacts/` is present. Then:

```
for n in POSTGRES_PASSWORD VIGIL_ANALYST_PASSWORD VIGIL_ADMIN_PASSWORD VIGIL_API_KEY; do echo "$n=$(openssl rand -hex 24)"; done > .env
echo "VIGIL_DOMAIN=vigil.example.com" >> .env
chmod 600 .env
docker compose -f compose.yaml -f compose.prod.yaml up -d --build
```
