# Sentiment Analysis API

A production-style wrapper around three transformer models — **BERTweet**,
**RoBERTa**, and **DistilBERT** — each fine-tuned on TweetEval sentiment
data as part of Kingston University's CI7525 NLP coursework (Group 8).
Callers can request a single model's prediction or compare all three.

## Status: Phase 6 in progress — Azure deployment verified end to end

Phases 1–5 are done. The API is now also deployed to Azure Container Apps,
backed by Azure Database for PostgreSQL, with a real prediction verified
logged to the cloud database. The multi-GPU/CPU training comparison
(the second half of Phase 6) is still to come.

## Why this project exists

The original coursework notebook trained BERTweet, RoBERTa, and DistilBERT
and evaluated them, but never saved the resulting weights — once the Colab
runtime ended, the trained models were gone. This project:

1. Fixes that gap — `train_models.ipynb` trains all three and adds the
   missing `save_pretrained()` step for each.
2. Wraps the saved models in a real API instead of leaving them in a notebook.
3. Lets callers pick a model or compare all three on the same input.
4. Will progressively add the engineering layers (DB logging, Docker,
   CI/CD, cloud deployment) a production ML system needs.

## Model choices and why they differ

- **BERTweet** and **RoBERTa** here are Twitter-pretrained sentiment models,
  *further fine-tuned* on 20,000 TweetEval training examples for 5 epochs —
  not trained from scratch.
- **DistilBERT** is fine-tuned from a general-purpose base
  (`distilbert-base-uncased`), which is part of why it scores lower on
  this domain-specific task.
- On the original coursework's full 12,284-example TweetEval test set:
  BERTweet F1 macro 0.7016, RoBERTa 0.6987, DistilBERT 0.6703.
- **BERTweet is the API default** given it scored highest, but any model
  can be requested explicitly, and `model="all"` returns all three for
  side-by-side comparison — useful for demonstrating the domain-pretrained
  vs. general-purpose tradeoff directly through the API.

## Setup

```bash
pip install -r requirements.txt
```

Train and save all three models: open `train_models.ipynb` in Google
Colab (GPU runtime — same T4 setup used for the original coursework),
run all cells, and it will train, evaluate, and download
`all-models.zip`. Unzip that into this project so you have:

```
models/
├── bertweet-sentiment/
├── roberta-sentiment/
└── distilbert-sentiment/
```

Then run the API:

```bash
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API documentation.

## Example requests

Single model (defaults to BERTweet):
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This is genuinely the best thing that has happened all week"}'
```

Specific model:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This is fine I guess", "model": "roberta"}'
```

Compare all three:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This is fine I guess", "model": "all"}'
```

```json
{
  "results": [
    {"model": "bertweet",   "label": "neutral",  "confidence": 0.61, "probabilities": {...}},
    {"model": "roberta",    "label": "neutral",  "confidence": 0.58, "probabilities": {...}},
    {"model": "distilbert", "label": "positive", "confidence": 0.44, "probabilities": {...}}
  ]
}
```

## Sanity-check results (Phase 1)

After the tokenizer fix, the API was manually tested across four cases to confirm correctness:

| Input | BERTweet | RoBERTa | DistilBERT |
|---|---|---|---|
| "This is genuinely the best thing that has happened all week" | positive (99.7%) | positive (99.9%) | positive (99.7%) |
| "This is the worst day of my life, everything is going wrong" | negative (99.7%) | negative (99.9%) | negative (99.4%) |
| "The meeting is scheduled for 3pm on Thursday" | neutral (99.5%) | neutral (99.9%) | neutral (99.7%) |
| "The food was great but the service was painfully slow" | negative (99.5%) | negative (89.6%) | neutral (51.0%, near-tie w/ negative 47.5%) |

The first three are unambiguous cases and all three models agree, as expected.
The fourth is a genuine test of nuance: BERTweet and RoBERTa both converge on
"negative", consistent with a well-known pattern in sentiment analysis — a
contrastive "but" clause tends to dominate perceived sentiment, and both are
pretrained on Twitter data where this pattern is common. DistilBERT is close
to a coin flip between negative and neutral. This isn't a failure — DistilBERT
was fine-tuned from a general-purpose base rather than a Twitter-sentiment
model, so it has less exposure to this pattern, and its near-50/50 split is
arguably a more honest signal of genuine ambiguity than a falsely confident
answer would be. This is the practical case for the `model="all"` comparison
mode: agreement across models is a weak confidence signal, and disagreement
is informative, not just noise.

## Debugging notes

**Bug found during Phase 1 testing:** the fine-tuned BERTweet model predicted
"neutral" with >98% confidence on clearly non-neutral text (e.g. "This is
genuinely the best thing that has happened all week"), while RoBERTa and
DistilBERT correctly predicted "positive" on the same input.

First hypothesis — gradient clipping was missing from the shared training
function relative to the original notebook — was tested and **ruled out**:
retraining with clipping restored produced the identical failure.

Root cause, found by writing a small script to compare how the tokenizer
handled a test sentence when loaded fresh from HuggingFace vs. reloaded from
the local saved checkpoint: `BertweetTokenizer.save_pretrained()` does not
correctly persist its `bpe.codes` merge-rules file. A tokenizer reloaded
from a local save silently degrades to character-level splitting (`"This"`
→ `['T@@','h@@','i@@','s']`) instead of real subword tokens — the model
was being fed garbage input at inference time, despite being trained
correctly, because training used the freshly-downloaded tokenizer in the
same session while the API reloaded the (broken) saved copy.

**Fix:** the tokenizer's vocabulary doesn't change during fine-tuning, so
`app/model.py` now always loads the tokenizer fresh from the original
HuggingFace checkpoint name, and only loads the fine-tuned *model weights*
from the local save. This sidesteps the save/load bug entirely rather than
working around it. RoBERTa and DistilBERT use standard tokenizer formats
that serialize correctly, which is why only BERTweet was affected.

Diagnosed by comparing predictions across all three models on the same
input via the `model="all"` API mode (isolated the bug to one model), then
writing a targeted script comparing tokenizer output fresh vs. reloaded
(found the actual mechanism) — a reminder that a plausible-looking first
hypothesis (gradient clipping) still needs to be tested, not just fixed
and assumed correct.

**Bug found while setting up Phase 3 locally on Windows:** predictions
returned correctly, but every one failed to log to Postgres with
`password authentication failed for user "postgres"` — despite the
password in `.env`, `docker-compose.yml`, and the container's actual
environment variables all matching exactly.

Ruled out in order, each with a concrete test rather than a guess:
1. Stale Docker volume from an earlier attempt — wiped it with
   `docker compose down -v` and recreated from scratch. Same error.
2. IPv6 vs IPv4 resolution of `localhost` — forced `127.0.0.1` explicitly
   in `DATABASE_URL`. Same error.
3. A bug in the app's SQLAlchemy/dotenv layer — wrote a minimal standalone
   script using raw `psycopg2` with hardcoded credentials, bypassing the
   app entirely. Still failed identically.

That last result was the key clue: if a completely independent script with
hardcoded correct credentials fails the same way, the problem isn't in
this codebase at all. Checked what was actually bound to port 5432 on
Windows with `netstat -ano | findstr :5432` — found **two separate
processes** listening on the same port. One was Docker; the other turned
out to be a pre-existing native PostgreSQL 18 Windows service, unrelated
to this project, silently intercepting every connection before it could
reach the Docker container. Stopping that service
(`net stop postgresql-x64-18`, run as Administrator) resolved it instantly.

Lesson worth keeping: when a password is verified correct at every layer
you control and the failure persists, the next step is checking whether
you're actually talking to the process you think you are — not doubling
down on credential/config changes.

## Running tests

```bash
pytest
```

Tests are split into groups by dependency: preprocessing and input-validation
tests always run (no model weights or database needed), real-prediction
tests skip with a clear reason if `models/` isn't present, and DB tests
skip with a clear reason if Postgres isn't reachable at `DATABASE_URL` —
so `pytest` works right after cloning, with tests activating progressively
as you set each piece up.

## Phase 3 — PostgreSQL logging

Every `/predict` call logs its result (input text, model, label, confidence,
full probability breakdown, timestamp) to a `predictions` table. Logging
runs as a FastAPI **background task**, after the response is already sent
to the caller — a slow or unreachable database adds zero latency to a
prediction, and if the database is down entirely, `log_prediction()`
catches the error, prints a warning, and the API keeps serving predictions
normally. That's a deliberate design choice: a logging outage should never
take down the core feature.

**Setup:**

```bash
# Start local Postgres
docker compose up -d db

# Copy the env template and adjust if needed
cp .env.example .env
```

The table is created automatically on first use — no manual migration step
needed for this scope.

**Monitoring queries** (`sql/queries.sql`): daily prediction volume, average
confidence over time per model (a simple drift proxy), label distribution
per model, low-confidence predictions flagged for review, and a model-
agreement rate for `model="all"` requests. These are the kind of queries
an ML system actually needs in production — not just "can I write a SELECT
statement," but "can I use SQL to notice when a model's behaviour changes."

## Phase 4 — Docker

The API and Postgres now run together via a single `docker-compose.yml`
covering both services.

**Design decision — model weights are mounted, not baked into the image.**
`models/` is ~1.3GB. Copying it into the image with `COPY models/ ./models/`
would make every build slow and produce a multi-gigabyte image just to
change a line of Python. Instead, `models/` is mounted as a **read-only
volume** at runtime. The image itself only contains code and dependencies,
stays small, and rebuilds in seconds; swapping model checkpoints (e.g.
after retraining) needs no rebuild at all, just a container restart.

**Design decision — CPU-only PyTorch.** The default PyPI `torch` wheel
bundles CUDA support, which is dead weight in a container with no GPU
access. The Dockerfile installs the CPU-only build explicitly first
(`--index-url https://download.pytorch.org/whl/cpu`), cutting a large
chunk of image size for something that would never be used anyway.

**Design decision — `python:3.11-slim` base, independent of the host.**
The host development machine hit real dependency-resolution problems on
Python 3.14 (Section 6.2 of the technical report — `torch==2.4.1` didn't
exist for that Python version, requiring relaxed version pins). The
container gets its own clean, pinned environment on a well-supported
Python version, regardless of whatever is installed on the machine running
Docker. This is one of the practical reasons to containerise an ML service
at all: it removes "works on my machine" as a category of problem.

**Setup:**

```bash
# Build and run both services together
docker compose up --build

# Or in the background
docker compose up -d --build
```

Visit `http://localhost:8000/docs` as before — this is now the
containerised app, not a locally-run `uvicorn` process. `DATABASE_URL`
for the containerised app points at the Postgres container by its Compose
service name (`db`), not `localhost` — a genuinely different value from
the `.env` used when running the API directly on the host, since the two
setups reach Postgres differently.

**Stopping everything:**

```bash
docker compose down
```

**Verified working end to end** (29 July 2026): `docker compose up --build`
successfully built the app image, started both containers, and a real
`/predict` request through the containerized API logged correctly to the
containerized Postgres instance — confirmed by querying the database
directly and seeing the new row alongside earlier non-containerized test
data in the same table.

**Debugging note:** the first build attempt failed repeatedly with
`failed to fetch oauth token: ... TLS handshake timeout` while pulling the
`python:3.11-slim` base image from Docker Hub — despite a stable internet
connection (tested on mobile hotspot). This is a known WSL2 networking
quirk: WSL2's internal network adapter can go stale after a network change
(e.g. switching from home wifi to a hotspot) without erroring visibly,
silently breaking Docker's ability to reach external registries. Fixed
with `wsl --shutdown` (forces WSL2's networking to fully reinitialize),
followed by restarting Docker Desktop. The build succeeded immediately
afterward with no other changes.

## Phase 5 — CI/CD (GitHub Actions)

Every push and pull request to `main`/`master` triggers `.github/workflows/ci.yml`,
which runs two jobs:

**`test`** — lints the codebase with `ruff`, then runs the full pytest suite
against a **real Postgres service container** spun up inside the CI job
(not a mock). This is a genuinely different environment than a fresh local
clone: `tests/test_db.py`'s tests actually execute in CI rather than
skipping, since Postgres is guaranteed reachable there. Model-dependent
tests still skip in CI, deliberately — the ~1.3GB of trained weights are
not committed to the repository (see `.gitignore`) or downloaded during
CI, so those tests behave exactly as they would on any fresh clone without
`models/` populated yet.

**`docker-build`** — builds the Docker image on every push (no registry
push, build-only). This catches Dockerfile or dependency breakage
immediately — e.g. a package that stops resolving, a typo in the
Dockerfile — rather than discovering it the next time someone tries to
deploy.

**Before wiring this up, the codebase was linted and fixed for real
issues** rather than assuming it was CI-ready: `ruff check` found 9 issues
(import ordering, an intentionally broad exception handler, outdated type
syntax). Seven were auto-fixed; the intentional blind `except Exception` in
`app/db.py` (necessary — it must catch *any* database failure so logging
never breaks predictions) was kept with a `noqa` justification rather than
narrowed incorrectly. This same lint pass also surfaced a real latent bug
in `tests/test_db.py`: its reachability check only caught
`OperationalError`, so a different exception type (e.g. from a
non-Postgres `DATABASE_URL`) would have crashed test collection entirely
instead of skipping gracefully. Fixed by broadening the catch and only
passing the psycopg2-specific `connect_timeout` argument when the URL is
actually a Postgres URL.

**Debugging note — CI job failed despite every actual step passing.** The
first two CI runs on GitHub both showed job failure, but every visible
step (`Lint`, `Run tests`, installs) showed a green checkmark — the
failure was in a hidden **"Post Set up Python"** cleanup step, with the
error `Cache folder path is retrieved for pip but doesn't exist on disk`.
Cause: `pip install --no-cache-dir` was copied into the workflow from the
Dockerfile, where avoiding pip's cache is correct (keeps the image small).
In GitHub Actions, `--no-cache-dir` means pip never populates
`~/.cache/pip`, so `actions/setup-python`'s `cache: pip` option — which
saves that folder between runs to speed up future builds — fails trying
to save a folder that was never created, and that failure marks the whole
job red even though the actual tests all passed. Fixed by dropping
`--no-cache-dir` from the CI install steps specifically, while correctly
keeping it in the Dockerfile — the same flag is right in one context and
wrong in the other, because the two environments optimize for different
things (image size vs. repeated-run speed).

**Verified working** (30 July 2026): after three iterations — the first
failed on lint (a missed file with unsorted imports), the second failed
on a pip-cache/Actions interaction, the third passed cleanly — both jobs
now run green on every push. All three failures were real, diagnosed
from actual CI logs rather than guessed at, and each fix is documented
above. This iteration history is itself left visible in the repository's
Actions tab as part of the project's history, not hidden or squashed away.

## Phase 6 — Azure Deployment

The API is deployed to **Azure Container Apps**, backed by **Azure
Database for PostgreSQL Flexible Server**, both provisioned via the Azure
CLI on an Azure for Students subscription.

**Live URL:** `https://sentiment-api-app.calmbeach-15a11a34.germanywestcentral.azurecontainerapps.io`

### Architecture decisions

- **Azure Container Registry (ACR)**, not GitHub Container Registry — simpler
  credential wiring into Container Apps (registry admin credentials vs. a
  separate PAT/token setup).
- **A separate `Dockerfile.azure`** that bakes model weights into the image,
  rather than reusing the main `Dockerfile`'s volume-mount approach (see
  Phase 4). This is a deliberate environment-specific tradeoff: local dev
  optimizes for fast rebuilds via a mounted volume; the cloud deployment
  optimizes for a single immutable, simple-to-deploy artifact. Azure Files
  volume mounts would be the more "correct" approach at larger scale, and
  are noted here as a known limitation, not an oversight.
- **A managed Postgres server**, not a containerized one, for a more
  production-realistic setup than Container Apps' more complex persistent-
  volume story would give for a demo project.

### Region restriction (found early, saved significant time)

The student subscription is restricted by an Azure Policy to exactly five
regions: `germanywestcentral`, `spaincentral`, `francecentral`,
`switzerlandnorth`, `swedencentral` — none of the UK/US regions initially
tried. Rather than continue guessing region names one at a time, the actual
policy was queried directly:
`az policy assignment list --query "[?displayName=='Allowed resource deployment regions']"`,
which returned the exact allowed list immediately. Postgres Flexible Server
specifically wasn't available in the first allowed region tried
(`germanywestcentral`) either, despite the region itself being permitted —
resolved by trying the next region on the list (`francecentral`).

### Debugging note — a red herring, then the real cause

After deployment, `/predict` returned `500 Internal Server Error` on every
request. Diagnosis required two full iterations:

**First hypothesis (tested, initially seemed to work, later proven not the
real fix): out-of-memory crash loop.** The container appeared to
crash-loop (log streaming kept disconnecting with "Kubernetes error
happened"), and the app loads three transformer models simultaneously —
a plausible OOM story on the initial 1 CPU / 2GB allocation. CPU/memory
was doubled to 2 CPU / 4GB. The problem persisted identically afterward,
which in hindsight should have been the signal to look elsewhere sooner.

**Actual root cause, found by checking revision status directly**
(`az containerapp revision list ... -o json`): the failing revision's
`runningStateDetails` read `"1/1 Pending:ImagePullBackOff on legion"` —
Azure was never able to pull the image at all, meaning every apparent
"crash" observed was actually a failed *pull*, not a running container
crashing. There was never a live process to log from, which is also why
log streaming kept disconnecting with nothing useful captured. Confirmed
by checking the registry directly (`az acr repository show-tags`), which
showed only the `latest` tag present — the `:azure` tag referenced by the
container app had never actually finished pushing, despite an earlier
`docker push` appearing to run without an explicit error at the time.

**Fix:** re-authenticated to the registry (`az acr login` — the prior
session token had expired) and re-ran `docker push` to completion, this
time explicitly confirming the full layer-by-layer push output rather than
assuming a prior attempt succeeded. Restarting the existing failed
revision did not pick up the corrected image (Container Apps appears to
cache a pull-failure state on a given revision); resolved by deploying a
genuinely new revision (`--revision-suffix v2`), which pulled successfully
on the first attempt.

**Lesson:** two unrelated problems were in play — a plausible-sounding but
ultimately incorrect resource-sizing hypothesis, and the real cause
(an incomplete push, invisible without directly inspecting revision
provisioning state rather than only the application-level symptom). Fixing
the wrong hypothesis first is a normal part of debugging distributed
systems and is documented here rather than edited out, consistent with
this project's practice of leaving false starts visible (see also Section
7 of the technical report and the equivalent debugging notes above for
Phases 1 and 3).

### Verification

A real `/predict` request was sent to the live Azure URL and returned a
correct result (positive, 99.74% confidence — matching every local and
Docker Compose test of the same input throughout this project). The
prediction was then confirmed present in Azure Database for PostgreSQL by
querying it directly from a local script, connecting to the Azure host the
same way the deployed app does — proving the full path (Container App →
Azure Postgres → persisted row) works end to end in the cloud, not just
locally.

### Cost management

The Postgres server runs on the `Standard_B1ms` Burstable tier (a paid
tier, low cost per hour) against the $100 Azure for Students credit.
It is stopped (`az postgres flexible-server stop`) when not actively being
used and started again before each session, to conserve credit — Azure
auto-restarts a stopped server after 7 days regardless, as a safeguard
against permanent data loss from prolonged inactivity.

## Roadmap

- [x] Phase 1 — Local model serving via FastAPI (all 3 models, selectable)
- [x] Phase 2 — Test suite (pytest)
- [x] Phase 3 — PostgreSQL request logging + monitoring queries
- [x] Phase 4 — Dockerize
- [x] Phase 5 — GitHub Actions CI/CD
- [x] Phase 6a — Azure deployment (done)
- [ ] Phase 6b — multi-GPU/CPU training-time comparison (not yet started)

## Original coursework attribution

Base fine-tuning logic and preprocessing adapted from
`NLP_part_B_CI7525_group8.ipynb`, CI7525 Group 8 (Sven Denish Christie,
Syed Muhammad Taha Ali), Kingston University.
