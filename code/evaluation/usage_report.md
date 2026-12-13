# Token Usage and Cost Analysis

- **Run:** Full Dataset Run
- **Generated (UTC):** 2026-12-13T12:43:11.024962+00:00
- **Total Requests in Run:** 500
- **Total Model Calls:** 75
- **Cache Hits:** 425
- **Errors:** 75
- **Total LLM Latency (sec):** 648.049

## Overall Totals and Per-Request Averages

| Metric | Value |
| --- | ---: |
| Requests in Run | 500 |
| Total Model Calls | 75 |
| Total Input Tokens | 0 |
| Total Output Tokens | 0 |
| Total Tokens | 0 |
| Average Tokens per Request | 0.00 |
| Estimated Total Cost (USD) | $0.000000 |
| Estimated Cost per Request (USD) | $0.000000 |

## Per-Model Breakdown

| Provider | Model Name | Calls | Cache Hits | Input Tokens | Output Tokens | Total Tokens | Input $/1M | Output $/1M | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| google | gemini-2.5-flash | 75 | 425 | 0 | 0 | 0 | $0.30 | $2.50 | $0.000000 |

## Notes

- All token counts are recorded directly from actual model API responses (or `0` on local cache hits / offline deterministic runs); no token counts are estimated or invented.
- Estimated USD costs are computed as `(input_tokens / 1,000,000) * input_cost_per_1m + (output_tokens / 1,000,000) * output_cost_per_1m` using configured model pricing.
