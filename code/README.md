# Campaign Decision Agent — Solution README

## Overview

This repository contains an end-to-end marketing budget allocation and experiment-analysis agent (`code/agent/orchestrator.py`), deterministic analytics and optimization modules (`code/analytics/`), creative copy/image/video inspection (`code/creative/`), observability/tracing (`code/observability/`), and an independent five-dimension evaluator (`code/evaluator/`).

## Setup Instructions

1. Create and activate a Python 3.11+ virtual environment from the repository root (the directory containing `code/` and `dataset/`):

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. *(Optional)* Copy `.env.example` to `.env` and set `GEMINI_API_KEY` and `GEMINI_MODEL` only if you want to enable optional `--live-llm` or `--live-vision` synthesis. The default scored pipeline runs deterministically without external API calls.

## One-Command Reproduction

From the repository root (with `dataset/` present):

```bash
python code/main.py run-all
```

This single command processes all 500 requests in `dataset/marketing_requests.csv`, writes `output.csv` at the repository root, writes 500 per-case execution traces under `traces/<case_id>.json`, and writes the token/cost report to `code/evaluation/usage_report.md`.

### Additional CLI Commands

- **Inspect & validate dataset:**
  ```bash
  python code/main.py inspect-data
  python code/main.py validate-data
  ```
- **Run independent evaluation:**
  ```bash
  python code/main.py evaluate --output output.csv --requests dataset/marketing_requests.csv
  ```
- **Run unit tests:**
  ```bash
  python -m pytest -q code/tests
  ```
- **Build submission archive (`code.zip`):**
  ```bash
  python code/main.py package
  ```

## How the Solution Uses Comparison Results

1. **Strict `as_of` Cutoff:** All SQLite queries (`code/repositories/`) filter deliveries, outcome reports, secondary reports, ad limits, and A/B test records by `<= request.as_of`. No post-cutoff data is ever read or cited.
2. **Completed A/B Test Analysis (`code/analytics/comparison_engine.py`):**
   - Verifies randomization and comparability (matching markets, audiences, platforms/placements, and dates; flagging pooled/confounded comparisons).
   - Verifies completeness (settled outcome counts and secondary observation windows by `as_of`).
   - Parses `varied` and `held_fixed` elements from `ab_tests` records (and cross-checks ad copy, CTA, and media metadata). Single-element causal attribution is permitted only when the test is randomized, comparable, complete, and varies a single element (`len(varied) == 1`); otherwise, attribution is restricted to the tested bundle.
   - Computes uncertainty intervals (`code/analytics/statistics.py`) and primary/secondary metric differences to inform budget allocation and rationale.
3. **Proposed Test Design (`code/analytics/experiment_analyzer.py`):**
   - When the request asks about running a new test or lacks sufficient completed evidence, the agent parses test pricing and target deadlines from `request.question` and checks cost feasibility (`estimated_cost_usd <= available_for_test_usd`) and schedule feasibility (`<= decision_deadline`), reserving test budget before or alongside rollout allocations.

## How the Independent Evaluator Reviews Decisions

`code/evaluator/run_evaluation.py` evaluates `output.csv` and `dataset/marketing_requests.csv` independently across five dimensions per case, writing `code/evaluation/evaluation.md`:

1. **Evidence (`evidence_evaluator.py`):** Verifies that all cited `evidence_refs_json` records exist, respect `as_of` cutoffs, and match the case's scopes/deliveries/tests.
2. **Reasoning (`reasoning_evaluator.py`):** Independently recomputes primary and secondary metrics (including `ad_limits`), secondary limit satisfaction, budget arithmetic (`unallocated_budget_usd == budget_usd - sum(allocations)`), and A/B comparison `arms`, `varied`, and proposed test budget/deadline feasibility.
3. **Decision (`decision_evaluator.py`):** Verifies scope/ad eligibility, secondary limit compliance on funded placements, ad fulfillment/spend caps, and objective alignment.
4. **Creative (`creative_evaluator.py`):** Checks creative copy, image, and video segment recommendations against actual ad catalog and `video_segment_metrics` records.
5. **Output Contract (`output_evaluator.py`):** Validates exact CSV header, 500-row `case_id` coverage, UTF-8 / LF encoding, compact single-line JSON arrays, `null` vs `0` semantics, and schema validity.

## Model, Cost, and Reproducibility Notes

- **Deterministic Default Mode:** By default (`live_llm=False`, `live_vision=False`), the orchestrator executes 100% deterministically using the SQLite repositories, analytics engines, and MILP/greedy budget optimizer.
- **Usage & Cost for Submitted Run:** `Total Model Calls: 0`, `Total Tokens: 0`, `Estimated Total Cost (USD): $0.000000`.
- **Reproducibility:** Because the default pipeline makes no stochastic LLM calls, rerunning `python code/main.py run-all` reproduces the exact same `output.csv` and `traces/` bit-for-bit. If `--live-llm` or `--live-vision` is enabled with a `GEMINI_API_KEY`, `GeminiPlannerClient` caches responses on disk by prompt/model key to reduce repeated API calls, though uncached live model calls introduce external API cost and potential nondeterminism.
