# Decay Monitoring Thresholds

## State Machine

```
created → benching → active → monitoring → decayed → disabled
                        ↑           │
                        └───────────┘ (recovery: IC ratio > 0.7)
```

## Decay Signal Evaluation

Each metric is evaluated independently. The **worst** signal across all provided metrics determines the overall decay signal.

| Metric | Healthy | Warning | Decayed | Critical |
|--------|---------|---------|---------|----------|
| IC Ratio (rolling/baseline) | > 0.7 | 0.5 – 0.7 | 0.3 – 0.5 | < 0.3 |
| IR (rolling window) | > 1.0 | 0.5 – 1.0 | 0.1 – 0.5 | < 0.1 |
| IC Positive Ratio | > 55% | 45% – 55% | 35% – 45% | < 35% |
| Sharpe Ratio (rolling/baseline, strategy only) | > 0.7 | 0.5 – 0.7 | 0.3 – 0.5 | < 0.3 |
| Sharpe (strategy only, fallback) | > 1.0 | 0.5 – 1.0 | 0.0 – 0.5 | < 0.0 |

> Note: A strategy is judged by its Sharpe ratio. The absolute Sharpe row applies only when the ratio is unavailable: fewer than 10 finite Sharpe entries, or a baseline Sharpe at or below 0.

## State Transition Rules

| Transition | Condition | Consecutive Requirement |
|------------|-----------|------------------------|
| active → monitoring | WARNING or worse | 3 consecutive periodic benches |
| monitoring → decayed | DECAYED or worse | 2 additional consecutive checks |
| monitoring → active | HEALTHY | 1 reading (recovery) |
| decayed → disabled | CRITICAL | 3 monitoring periods |
| disabled → active | Manual enable | — |

## Trigger Modes

1. **Manual**: Agent calls `sdm_decay_scan(universe=...)` tool
2. **Scheduled**: `ScheduledResearchExecutor` configured with periodic scan job
3. **Passive**: Each `alpha_bench` run updates the scanned factor's decay snapshot

## Baseline Calculation

Both tools read the newest `initial` and `periodic` bench entries (10 for `sdm_status(action="decay_check")`, 20 for `sdm_decay_scan`) and skip non-finite values.

- Baseline = average of the oldest 5 of those entries
- Rolling = average of the most recent 5 entries
- IC ratio = rolling_ic_mean / baseline_ic_mean; Sharpe ratio = rolling_sharpe / baseline_sharpe
- Both ratios need at least 10 finite entries, so the two windows do not overlap, and a positive baseline

## Configuration

All thresholds are configurable via `DecayThresholds` dataclass in `src/strategy_store/decay.py`.
