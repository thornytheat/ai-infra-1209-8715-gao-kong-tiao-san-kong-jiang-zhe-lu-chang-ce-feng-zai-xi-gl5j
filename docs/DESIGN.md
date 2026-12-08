# Dropzone Pad Rank — Architecture & Engineering Design

## 1. System Context & Problem Statement

Skydiving dropzone ground control assigns incoming canopy flights to landing pads across diverse surface zones (`turf`, `packed_sand`, `gravel_pad`, `pea_gravel`). Raw suitability scores alone create unsafe clustering on a single surface zone and risk routing jumpers into active windcone maintenance or peak crosswind-shear windows. `dropzone_pad_rank` provides a deterministic, pure-Python-3.11-stdlib ranking and reranking backend that normalizes telemetry, filters out-of-distribution (OOD) anomalies, enforces surface-type diversity, and applies half-open time-window safety constraints.

## 2. Module Topology & Dependency DAG

The package is structured as eight isolated subpackages under `src/dropzone_pad_rank/` coordinated by a top-level `dispatcher`:

1. `jumper_pref_prep`: Sanitizes sortie payloads (BOM, zero-width characters, fullwidth Unicode, emoji), computes canopy wing-loading (`lb/sqft`), and enforces USPA license tier limits (`A/B/C/D`).
2. `gust_welford_norm`: Executes single-pass Welford online mean/variance standardization over gust shear, turbulence index, and obstacle clearance, protecting against catastrophic cancellation on large baseline offsets and zero-variance slices.
3. `landing_match_ranker`: Computes multi-class suitability logits, shifted LogSumExp/Softmax (`±500` logit stability), temperature calibration, free-energy OOD rejection, and batch-invariant scoring keyed by `config_hash`.
4. `turf_div_mix`: Applies Hamilton largest-remainder slot-quota conservation (`Decimal`) and sliding-window surface scattering across `turf`, `packed_sand`, `gravel_pad`, and `pea_gravel`.
5. `windcone_maint_rerank`: Evaluates half-open `[start_utc, end_utc)` windcone maintenance and crosswind-shear windows alongside exponential telemetry freshness decay, cached by `config_hash`.
6. `dropzone_policy_vault`: Persists versioned dispatch policies in SQLite WAL with `BEGIN IMMEDIATE` optimistic locking, automatic read-only fallback when storage is non-writable, and cross-module `config_hash` cache invalidation broadcast.
7. `chute_rank_journal`: Appends ranking decisions and invalidation events into a SHA-256 hash-chained SQLite WAL audit ledger with atomic (`NamedTemporaryFile` + `os.fsync` + `os.replace`) JSON export.
8. `pad_ranking_eval`: Evaluates final ranked slates with NDCG@k, Shannon surface diversity entropy, quota L1 deviation, and crosswind-window compliance rate.

Dependency direction is strictly acyclic:
- `jumper_pref_prep`, `gust_welford_norm`, `chute_rank_journal`: zero inter-module dependencies.
- `landing_match_ranker` -> `jumper_pref_prep.contracts`, `gust_welford_norm.contracts`.
- `turf_div_mix` -> `landing_match_ranker.contracts`.
- `windcone_maint_rerank` -> `jumper_pref_prep.contracts`, `turf_div_mix.contracts`.
- `dropzone_policy_vault` -> `landing_match_ranker.service`, `windcone_maint_rerank.service`, `chute_rank_journal.service` (cache invalidation hooks).
- `pad_ranking_eval` -> `turf_div_mix.contracts`, `windcone_maint_rerank.contracts`.

## 3. Numerical Stability & Consistency Guarantees

- **Catastrophic Cancellation Avoidance**: `gust_welford_norm` uses Welford's recurrence (`delta = x - mean`, `mean += delta / n`, `m2 += delta * (x - mean)`) instead of sum-of-squares `E[X^2] - E[X]^2`, preserving variance precision under `1e5` telemetry offsets.
- **Logit Overflow Immunity**: `landing_match_ranker` shifts every logit vector by `max(logits)` before exponentiation in both Softmax and free-energy `E(x) = -T * logsumexp(logits / T)`.
- **Batch Invariance**: Inference depends exclusively on per-candidate features (`StandardizedPadFeatures` + `JumperDispatchProfile`) and policy weights, guaranteeing identical logits, probabilities, and OOD energy whether scored singly or in a batch.
- **Slot Conservation**: `turf_div_mix` uses `decimal.Decimal` quotients and largest remainders so allocated surface quotas sum exactly to `total_slots`.

## 4. Persistence, Concurrency & Read-Only Degradation

- `dropzone_wal.py` configures SQLite with `journal_mode=WAL`, `synchronous=NORMAL`, and `busy_timeout=5000`.
- Policy writes acquire `BEGIN IMMEDIATE` and execute `UPDATE ... WHERE policy_id = ? AND version = ?`, raising `OptimisticLockConflictError` when `rowcount != 1`.
- If the database parent directory is non-writable or blocked by a regular file, `dropzone_policy_vault` and `chute_rank_journal` enter read-only fallback mode seeded from `configs/dispatch_policies.json` so read queries and offline scoring remain operational.
- Publishing, rolling back, or tripping a policy broadcasts the new SHA-256 `config_hash` to `landing_match_ranker`, `windcone_maint_rerank`, and `chute_rank_journal`.

## 5. Verification & Operational Interfaces

- **CLI** (`python3 -m dropzone_pad_rank.cli`): `demo`, `degraded`, `rerank`, `policy (list|publish|rollback)`, and `eval`.
- **HTTP Server** (`python3 -m dropzone_pad_rank.server`): `ThreadingHTTPServer` exposing `/healthz`, `/routes`, `/api/dropzone/policies`, `/api/dropzone/policies/publish`, `/api/dropzone/policies/rollback`, `/api/dropzone/rerank`, `/api/dropzone/journal`, and `/api/dropzone/eval`.
