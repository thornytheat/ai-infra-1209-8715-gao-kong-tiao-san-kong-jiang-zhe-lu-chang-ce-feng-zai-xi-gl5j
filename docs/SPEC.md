# Dropzone Pad Rank — Data Contracts & Mathematical Specification

## 1. Units & Physical Ranges

| Field | Unit | Valid Domain | Default / Fallback |
|---|---|---|---|
| `exit_weight_lb` | `lb` (pounds) | `(60.0, 450.0]` | Required (`ValueError` if `<= 0`) |
| `canopy_area_sqft` | `sqft` (square feet) | `(50.0, 450.0]` | Required (`ValueError` if `<= 0`) |
| `wing_loading_lb_sqft` | `lb/sqft` | `exit_weight_lb / canopy_area_sqft` | Computed |
| `crosswind_limit_kt` | `kt` (knots) | `[0.0, 35.0]` | `min(requested, tier_cap)` |
| `surface_gust_shear_kt` | `kt` | finite float | Non-finite rejected |
| `turbulence_index` | dimensionless `[0, 1+]` | finite float | Non-finite rejected |
| `obstacle_clearance_m` | `m` (meters) | finite float | Non-finite rejected |
| `target_landing_utc` | integer epoch seconds | `>= 0` | Parsed from int or ISO-8601 UTC |
| `surface_type` | enum string | `turf`, `packed_sand`, `gravel_pad`, `pea_gravel` | Normalized NFKC lowercase |

### USPA License Envelope Caps

| Tier | Max Crosswind (`kt`) | Max Wing Loading (`lb/sqft`) | Min Obstacle Clearance (`m`) |
|---|---|---|---|
| `A` | `12.0` | `1.10` | `120.0` |
| `B` | `15.0` | `1.30` | `95.0` |
| `C` | `18.0` | `1.55` | `75.0` |
| `D` | `22.0` | `2.10` | `55.0` |

## 2. Core Data Structures

- `JumperDispatchProfile`: `callsign`, `license_tier`, `exit_weight_lb`, `canopy_area_sqft`, `wing_loading_lb_sqft`, `crosswind_limit_kt`, `max_wing_loading_lb_sqft`, `min_clearance_m`, `target_landing_utc`, `sanitized_flags`.
- `LandingPadCandidate`: `pad_id`, `surface_type`, `base_suitability`, `surface_gust_shear_kt`, `turbulence_index`, `obstacle_clearance_m`, `instant_crosswind_kt`, `telemetry_utc`, `maintenance_windows`, `crosswind_windows`.
- `StandardizedPadFeatures`: `pad_id`, `shear_z`, `turbulence_z`, `clearance_z`, `zero_variance_features`.
- `CalibratedPadScore`: `pad_id`, `surface_type`, `raw_logits`, `calibrated_probs`, `affinity_score`, `free_energy`, `feature_radius`, `is_ood`, `ood_reason`, `config_hash`.
- `SurfaceQuotaPlan`: `total_slots`, `quotas` (`dict[str, int]`), `remainders` (`dict[str, str]`).
- `RerankedPadEntry`: `rank`, `pad_id`, `surface_type`, `final_score`, `affinity_score`, `freshness_decay`, `age_sec`, `diversity_relaxed`, `config_hash`.
- `DropzonePolicyRecord`: `policy_id`, `version`, `status`, `config_hash`, `payload`, `updated_utc`, `author`, `change_note`.
- `JournalEntry`: `seq`, `prev_hash`, `entry_hash`, `event_type`, `config_hash`, `request_id`, `payload_json`, `created_utc`.
- `EvalReport`: `ndcg_at_k`, `surface_entropy`, `surface_evenness`, `quota_l1_deviation`, `crosswind_compliance_rate`, `violations`, `passed`.

## 3. Mathematical Formulas & Tolerances

### 3.1 Single-Pass Welford Standardization

For sequence $x_1, \dots, x_n$:
$$\mu_0 = 0,\quad M_{2,0} = 0$$
$$\delta_i = x_i - \mu_{i-1},\quad \mu_i = \mu_{i-1} + \frac{\delta_i}{i},\quad M_{2,i} = M_{2,i-1} + \delta_i (x_i - \mu_i)$$
$$\sigma = \sqrt{\frac{M_{2,n}}{\max(1, n - \text{ddof})}}$$
If $n < 2$ or $\sigma \le 10^{-12}$, $z_i = 0.0$ and the feature is marked in `zero_variance_features`.

### 3.2 Shifted LogSumExp, Softmax & Free-Energy OOD

For logits $L = (l_1, \dots, l_m)$ and temperature $T > 0$:
$$l^* = \max_j \frac{l_j}{T}, \quad \text{LSE}_T(L) = l^* + \ln \sum_{j=1}^m \exp\left(\frac{l_j}{T} - l^*\right)$$
$$p_j = \exp\left(\frac{l_j}{T} - \text{LSE}_T(L)\right), \quad E(x) = -T \cdot \text{LSE}_T(L)$$
OOD gate rejects candidate when:
$$E(x) > \theta_{\text{energy}} \quad \text{or} \quad \sqrt{z_{\text{shear}}^2 + z_{\text{turb}}^2 + z_{\text{clear}}^2} > \theta_{\text{radius}} \quad \text{or} \quad \max_j p_j < \theta_{\text{conf}}$$
Batch-invariance tolerance: $|\text{score}_{\text{single}} - \text{score}_{\text{batch}}| \le 10^{-12}$.

### 3.3 Hamilton Largest-Remainder Quota Conservation

Given positive surface weights $w_s$ and integer slot count $K \ge 0$:
$$q_s^{\text{exact}} = K \cdot \frac{w_s}{\sum_u w_u}, \quad q_s^{\text{floor}} = \lfloor q_s^{\text{exact}} \rfloor, \quad r_s = q_s^{\text{exact}} - q_s^{\text{floor}}$$
Remaining $K - \sum_s q_s^{\text{floor}}$ slots are distributed one per surface in descending order of $(r_s, w_s, \text{reverse\_lex}(s))$, guaranteeing $\sum_s q_s = K$.

### 3.4 Half-Open Window Exclusion & Freshness Decay

A maintenance or exceeding crosswind window $[t_{\text{start}}, t_{\text{end}})$ excludes a candidate iff:
$$t_{\text{start}} \le t_{\text{landing}} < t_{\text{end}}$$
Thus $t_{\text{landing}} = t_{\text{start}}$ is excluded, while $t_{\text{landing}} = t_{\text{end}}$ is permitted.
Telemetry freshness decay with half-life $H > 0$:
$$d(\Delta t) = \exp\left(-\ln(2) \cdot \frac{\max(0, t_{\text{landing}} - t_{\text{telemetry}})}{H}\right)$$
$$S_{\text{final}} = S_{\text{affinity}} + w_{\text{fresh}} \cdot d(\Delta t)$$

### 3.5 Evaluation Metrics

- $\text{DCG}@k = \sum_{i=1}^{\min(k, |R|)} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}$, $\text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$ (`0.0` if $\text{IDCG}@k = 0$).
- Shannon surface entropy: $H = -\sum_{s} p_s \log_2(p_s)$, evenness $= H / \log_2(4)$.

## 4. Persistence & Audit Contracts

- **SQLite WAL**: `dropzone_policies` (`policy_id` PK, `version`, `status`, `config_hash`, `payload_json`, `updated_utc`, `author`, `change_note`), `dropzone_policy_revisions`, and `chute_rank_journal`.
- **Hash Chain**: `entry_hash = sha256(f"{seq}|{prev_hash}|{event_type}|{config_hash}|{created_utc}|{payload_json}")` with genesis `prev_hash = "0" * 64`.
- **Atomic Export**: Write to temporary file in destination directory -> `flush()` + `os.fsync()` -> `os.replace()`.

## 5. HTTP API Summary

- `GET /healthz`
- `GET /routes`
- `GET /api/dropzone/policies`
- `POST /api/dropzone/policies/publish`
- `POST /api/dropzone/policies/rollback`
- `POST /api/dropzone/rerank`
- `GET /api/dropzone/journal`
- `POST /api/dropzone/eval`
