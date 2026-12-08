> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Skydiving Dropzone Pad Rank (`dropzone_pad_rank`)

Pure Python 3.11 standard-library backend service for skydiving dropzone ground control: fine-grained landing pad ranking, landing surface diversity scatter (`turf`, `packed_sand`, `gravel_pad`, `pea_gravel`), and half-open crosswind-shear / windcone-maintenance window reranking.

## Features

- **Dispatch Context Normalization**: Sanitizes jumper callsigns and sortie telemetry (BOM, zero-width spaces, fullwidth Unicode, emoji), computes canopy wing-loading (`lb/sqft`), and enforces USPA license envelope limits (`A/B/C/D`).
- **Numerically Stable Telemetry Standardization**: Single-pass Welford variance standardization across surface-gust shear, turbulence index, and obstacle clearance, avoiding catastrophic cancellation on large baseline offsets and safe-guarding zero-variance slices.
- **Calibrated Scoring & OOD Gate**: Shifted LogSumExp/Softmax (`±500` logit stability), temperature scaling, free-energy OOD rejection, and strict batch-invariant single-vs-batch evaluation.
- **Surface Diversity Scatter**: Hamilton largest-remainder slot-quota conservation combined with sliding-window surface scattering across `turf`, `packed_sand`, `gravel_pad`, and `pea_gravel`.
- **Crosswind & Maintenance Rerank**: Half-open `[start_utc, end_utc)` windcone maintenance and crosswind-shear exclusion with exponential telemetry freshness decay.
- **Optimistic-Lock Policy Vault & Hash-Chain Journal**: SQLite WAL `BEGIN IMMEDIATE` optimistic locking, automatic read-only fallback on non-writable storage, downstream `config_hash` cache invalidation broadcast, and SHA-256 hash-chained audit export.

## Quick Start

```bash
# Run full unit and integration tests
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Run standard demo sortie
PYTHONPATH=src python3 -m dropzone_pad_rank.cli demo

# Run degraded & boundary telemetry suite
PYTHONPATH=src python3 -m dropzone_pad_rank.cli degraded

# Start HTTP API server on port 21715
PYTHONPATH=src python3 -m dropzone_pad_rank.server --host 127.0.0.1 --port 21715
```

## HTTP Endpoints

- `GET /healthz` — Service liveness, SQLite WAL / read-only status, active `config_hash`
- `GET /routes` — Registered endpoint inventory
- `GET /api/dropzone/policies` — List stored policy versions and active policy
- `POST /api/dropzone/policies/publish` — Publish new policy with optimistic version lock & cache invalidation
- `POST /api/dropzone/policies/rollback` — Roll back to a historical policy revision
- `POST /api/dropzone/rerank` — Run full ranking, diversity scatter, and crosswind-window rerank pipeline
- `GET /api/dropzone/journal` — Inspect hash-chained audit journal and verify chain integrity
- `POST /api/dropzone/eval` — Compute NDCG@k, surface entropy, quota deviation, and crosswind compliance
