# Data Dictionary — HackerRank Orchestrate December 2026

Generated from direct inspection of `dataset/` files and SQLite databases (`docs/schema_report.json`).

---

## 1. CSV Files

### `dataset/marketing_requests.csv` (500 rows) & `dataset/sample_marketing_requests.csv` (37 rows)

| Column | Type | Nulls (500) | Description |
| --- | --- | --- | --- |
| `case_id` | string | 0 | Unique request identifier (e.g., `case_36`, `case_01`). Join key to `case_scopes.case_id`. |
| `campaign_id` | string | 0 | Campaign identifier (e.g., `campaign_02`). Maps to `ads.campaign_id` and `dataset/campaign_briefs/*.md`. |
| `question` | string | 0 | Natural-language client request, constraints, test pricing/timing terms, or creative/comparison instructions. |
| `as_of` | ISO date (`YYYY-MM-DD`) | 0 | Decision cutoff date. Only records with `reported_on <= as_of` (and `effective_on <= as_of` where applicable) are visible. |
| `decision_deadline` | ISO date (`YYYY-MM-DD`) | 0 | Deadline by which the client needs the decision (or test result if specified in `question`). |
| `budget_usd` | float | 0 | Total available rollout budget in USD for this request. |
| `objective` | enum string | 0 | Primary objective: `cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`. |
| `success_event` | string | 0 | Qualifying outcome event name (30 distinct values, matched against `outcome_reports.event` where `stage = 'outcome'`). |
| `outcome_value_usd` | float (nullable) | 464 | Unit value per qualifying outcome in USD (used in `net_value` when not overridden by `question` terms). |
| `incentive_cost_usd` | float (nullable) | 490 | Per-outcome incentive/offer cost in USD (deducted in `net_value` when applicable). |
| `secondary_metric` | string | 0 | Protected secondary metric name (33 distinct values, matched against `secondary_reports.metric`). |
| `secondary_operator` | enum string | 0 | Limit comparator: `<=` or `>=`. |
| `secondary_limit_pct` | float | 0 | Secondary metric threshold in percent (0–100 scale, e.g., `10.0` means `10%`). |

### `dataset/sample_output.csv` (37 rows) & `dataset/output.csv` (header template)

Columns in exact required order:
1. `case_id`
2. `allocations_json` — JSON array of `{"ad_variant_id", "scope": {"scope_id"}, "allocation_usd"}`
3. `unallocated_budget_usd` — numeric USD remaining after rollout allocations (`budget_usd - sum(allocations)`)
4. `decision_metrics_json` — JSON array of `{"ad_variant_id", "scope": {"scope_id"}, "primary": {...}, "secondary": {...}}`
5. `creative_recommendations_json` — JSON array of `{"ad_variant_id", "element", "reference", "proposed_change", ...}`
6. `comparisons_json` — JSON array of analyzed (`status="analyzed"`) and/or proposed (`status="proposed"`) A/B comparisons
7. `evidence_refs_json` — JSON array of `{"source_id", "detail"}`
8. `rationale` — concise, evidence-backed explanation

---

## 2. SQLite Databases

### `case_scopes.sqlite` -> `case_scopes` (1,239 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `scope_id` | TEXT (PK) | 0 | Unique scope identifier (e.g., `scope_29`). |
| `case_id` | TEXT | 45 | Request ID (`NULL` for peer benchmark scopes). |
| `country` | TEXT | 0 | ISO country code (e.g., `US`, `KR`). |
| `region` | TEXT | 0 | City/region (e.g., `Boston`, `Seattle`, `Seoul`). |
| `audience` | TEXT | 0 | Target audience description. |
| `platform` | TEXT | 0 | `Facebook`, `Fanout`, `Google Ads`, `Instagram`, `LinkedIn`, `YouTube`. |
| `channel` | TEXT | 0 | Placement channel (e.g., `facebook_feed`). |
| `device` | TEXT | 0 | `desktop`, `mobile`, `tablet`. |
| `os` | TEXT | 0 | `Android`, `ChromeOS`, `Linux`, `Windows`, `iOS`, `iPadOS`, `macOS`, `web`. |
| `language` | TEXT | 2 | Locale/language code (e.g., `ko-KR`, or `NULL`). |
| `age_band` | TEXT | 0 | Age band (e.g., `18+`, `25–44`). |
| `eligible` | INTEGER | ? | `1` = eligible, `0` = ineligible, `NULL` = peer/unspecified. |
| `max_spend_usd` | REAL | 593 | Scope-level maximum spend cap in USD (`NULL` if uncapped or peer). |

### `ads.sqlite` -> `ads` (221 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `ad_id` | TEXT (PK) | 0 | Unique ad variant ID (e.g., `ad_12`). |
| `campaign_id` | TEXT | 0 | Campaign ID (`campaign_01`..`campaign_30`). |
| `ad_copy` | TEXT | 3 | Ad body/headline copy. |
| `cta` | TEXT | 18 | Call-to-action button label (e.g., `Install Now`, `Shop Now`). |
| `media_path` | TEXT | 8 | Relative path under `dataset/` (e.g., `media/starbucks/...mp4`), or empty/null for text-only ads. |
| `ad_source` | TEXT | 0 | `campaign` (client ad) or `peer` (competitor/peer benchmark ad). |
| `brand` | TEXT | 0 | Brand name (e.g., `Starbucks`, `Dunkin’`). |

### `delivery_report.sqlite` -> `delivery_report` (2,155 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `delivery_id` | TEXT (PK) | 0 | Unique delivery record ID (e.g., `delivery_01`). |
| `scope_id` | TEXT | 0 | FK to `case_scopes.scope_id`. |
| `delivery_date` | TEXT | 0 | Date the delivery ran (`YYYY-MM-DD`). |
| `impressions` | INTEGER | 0 | Impression count. |
| `clicks` | INTEGER | 0 | Click count. |
| `interactions` | INTEGER | 0 | Total interaction count. |
| `video_starts` | INTEGER | 1,252 | Video start count (`NULL` for non-video ads). |
| `spend_usd` | REAL | 0 | Historical spend in USD for this delivery. |
| `ad_id` | TEXT | 0 | FK to `ads.ad_id`. |

### `outcome_reports.sqlite` -> `outcome_reports` (4,571 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `report_id` | TEXT (PK) | 0 | Source record ID (e.g., `outcome-report_01`). |
| `delivery_id` | TEXT | 0 | FK to `delivery_report.delivery_id`. |
| `event` | TEXT | 0 | Event name (e.g., `attributed_new_install`, `first_fulfilled_attributed_app_order`). |
| `stage` | TEXT | 0 | `funnel` or `outcome`. |
| `count` | INTEGER | 62 | Event count (`NULL` when pending at `reported_on`). |
| `reported_on` | TEXT | 0 | Availability date (`YYYY-MM-DD`) — **use for `as_of` cutoff**. |
| `settles_on` | TEXT | 4,509 | Expected settlement date when `count` is pending (`NULL` once settled). |
| `measurement_definition` | TEXT | 4,049 | Optional definition/rule text for the outcome. |

### `secondary_reports.sqlite` -> `secondary_reports` (2,193 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `report_id` | TEXT (PK) | 0 | Source record ID (e.g., `secondary-report_01`). |
| `delivery_id` | TEXT | 0 | FK to `delivery_report.delivery_id`. |
| `metric` | TEXT | 0 | Secondary metric name. |
| `numerator` | INTEGER | 77 | Numerator count (`NULL` when pending). |
| `denominator` | INTEGER | 0 | Denominator count. |
| `window_days` | INTEGER | 0 | Observation window in days (`2`–`8`). |
| `reported_on` | TEXT | 0 | Availability date (`YYYY-MM-DD`) — **use for `as_of` cutoff**. |
| `settles_on` | TEXT | 2,116 | Expected settlement date when `numerator` is pending. |

### `ad_limits.sqlite` -> `ad_limits` (792 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `limit_id` | TEXT (PK) | 0 | Source record ID (e.g., `ad-limit_01`). |
| `scope_id` | TEXT | 0 | FK to `case_scopes.scope_id`. |
| `ad_id` | TEXT | 0 | FK to `ads.ad_id`. |
| `max_spend_usd` | REAL | 0 | Ad+scope spend cap in USD. |
| `remaining_capacity` | INTEGER | ? | Remaining fulfillment/unit capacity (`NULL`, `0`, or positive integer). |
| `effective_on` | TEXT | 0 | Date the limit takes effect (`YYYY-MM-DD`). |
| `reported_on` | TEXT | 0 | Availability date (`YYYY-MM-DD`) — **use for `as_of` cutoff**. |
| `reason` | TEXT | 0 | Explanation of the limit. |

### `ab_tests.sqlite` -> `ab_tests` (210 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `comparison_id` | TEXT | 0 | Experiment ID (e.g., `ab-test_01`). |
| `arm_id` | TEXT | 0 | Arm ID (`arm_01`, `arm_02`). |
| `delivery_id` | TEXT | 0 | FK to `delivery_report.delivery_id` (an arm can span multiple deliveries). |
| `assignment_method` | TEXT | 0 | Randomization/assignment description. |
| `changed_element` | TEXT | 0 | What changed between control and treatment. |
| `held_fixed` | TEXT | 0 | What was held constant across arms. |
| `reported_on` | TEXT | 0 | Availability date (`YYYY-MM-DD`) — **use for `as_of` cutoff**. |

### `video_segment_metrics.sqlite` -> `video_segment_metrics` (594 rows)
| Column | Type | Nulls | Notes |
| --- | --- | --- | --- |
| `segment_report_id` | TEXT (PK) | 0 | Source record ID (e.g., `video-segment_01`). |
| `delivery_id` | TEXT | 0 | FK to `delivery_report.delivery_id`. |
| `segment_start_ms` | INTEGER | 0 | Segment start timestamp in milliseconds from start of linked video. |
| `segment_end_ms` | INTEGER | 0 | Segment end timestamp in milliseconds. |
| `playbacks_at_start` | INTEGER | 0 | Viewers entering the segment. |
| `playbacks_at_end` | INTEGER | 0 | Viewers completing the segment. |
| `cta_clicks` | INTEGER | 0 | CTA clicks during this segment. |
| `reported_on` | TEXT | 0 | Availability date (`YYYY-MM-DD`) — **use for `as_of` cutoff**. |

---

## 3. Campaign Briefs & Media Assets

- **`dataset/campaign_briefs/`**: 30 Markdown files (one per campaign, e.g., `starbucks.md`, `apple.md`, `target.md`, etc.).
- **`dataset/media/`**: 88 files total — 60 `.jpg` images and 28 `.mp4` videos organized in brand subdirectories.
