# Vibration Trend Classification and Onset Estimation

make.fun bounty entry by [@azazul](https://make.fun/u/azazul) — `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

## What it does

`main.py` (Python 3, standard library only, deterministic) reads a directory of
vibration time-series cases (`.in` JSON files) and writes one `.out` JSON per
case with a `label` and an `onset_time`:

- `sustained_rise` — a lasting rise in vibration level
- `step_stable` — a step to a new stable level
- `spike_recovery` — a spike that mostly recovers
- `no_change` — no confirmed change
- `insufficient_data` — too few active readings, too short an active span, or
  only a short elevated tail (rules A/B/C)

Onset is the start of the change, estimated within 4 days of the true
bracketing interval.

## Approach

- Log-transform the values; split off floor/inactive readings and glitches.
- Segment the active log-series by binary segmentation.
- Decide the label from segment levels, final departure and recovery profile.
- Refine the onset with a shape-aware hinge fit (flat-then-quadratic for
  accelerating rises, anchored flat-then-linear for slow rises, free-line for
  fast rises), accepted only inside a credibility window so early noise drift
  cannot pull the onset back.

## Local scores

- Kit dev examples: **8/8 PASS** (house checker)
- Synthetic set, seed 7: **36/36 PASS**
- 13-seed synthetic head-to-head: **407/468 (87.0%)**
- Performance: slowest 30,000-element case **416 ms** (limit 1,200 ms/case)
- Determinism: repeated runs byte-identical

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/cases MAKEFUN_OUTPUT_DIR=/path/to/out python3 main.py
```

## License

MIT — see [LICENSE](LICENSE).
