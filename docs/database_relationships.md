# Database Relationships & Time-Cutoff Rules

## Entity-Relationship Diagram

```mermaid
erDiagram
    MARKETING_REQUESTS ||--o{ CASE_SCOPES : "case_id"
    MARKETING_REQUESTS }o--|| CAMPAIGN_BRIEFS : "campaign_id"
    MARKETING_REQUESTS ||--o{ ADS : "campaign_id"
    CASE_SCOPES ||--o{ DELIVERY_REPORT : "scope_id"
    ADS ||--o{ DELIVERY_REPORT : "ad_id"
    CASE_SCOPES ||--o{ AD_LIMITS : "scope_id"
    ADS ||--o{ AD_LIMITS : "ad_id"
    DELIVERY_REPORT ||--o{ OUTCOME_REPORTS : "delivery_id"
    DELIVERY_REPORT ||--o{ SECONDARY_REPORTS : "delivery_id"
    DELIVERY_REPORT ||--o{ AB_TESTS : "delivery_id"
    DELIVERY_REPORT ||--o{ VIDEO_SEGMENT_METRICS : "delivery_id"
```

## Join Cardinality & Safety Rules

1. **`marketing_requests` -> `case_scopes`** (`1 : N` on `case_id`):
   - Client scopes have `case_id = request.case_id`.
   - Peer benchmark scopes have `case_id IS NULL` (linked via `delivery_report.ad_id` -> `ads.ad_id` where `ads.campaign_id = request.campaign_id` and `ads.ad_source = 'peer'`).
2. **`case_scopes` -> `delivery_report`** (`1 : N` on `scope_id`):
   - Multiple deliveries can exist for the same `(scope_id, ad_id)` across dates or experiment arms.
   - **Never join `outcome_reports` directly to `secondary_reports` on `delivery_id`** — that would create a `M : N` Cartesian product and duplicate spend/counts. Always query and aggregate each table independently by `delivery_id`!
3. **`ads` -> `media/`** (`1 : 0..1` on `media_path`):
   - Text-only ads have `media_path` empty or `NULL`.
4. **`ad_limits`** (`(scope_id, ad_id)`):
   - Filter by `reported_on <= as_of` and `effective_on <= as_of` (if multiple limits exist for the same `(scope_id, ad_id)`, take the latest effective one as of `as_of`).
5. **`ab_tests`** (`(comparison_id, arm_id, delivery_id)`):
   - An arm (`arm_01`, `arm_02`) can map to one or more `delivery_id` rows. Aggregate deliveries per arm only after validating `reported_on <= as_of`.

## Time-Cutoff Semantics (`as_of`)

- **`reported_on`**: Authoritative availability date across `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, and `video_segment_metrics`. Filter all queries with `reported_on <= as_of`.
- **`settles_on`**: Present on pending rows (`count IS NULL` in `outcome_reports` or `numerator IS NULL` in `secondary_reports`). If `reported_on <= as_of` and `count IS NULL`, the metric status is `pending` (do not treat as `0`).
- **`delivery_date`**: Date the ad ran (`delivery_report.delivery_date`). Also verify `delivery_date <= as_of`.
