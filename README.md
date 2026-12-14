# Walk-Forward Validator

[![Tests](https://github.com/SBNAV/walk-forward-validator/actions/workflows/test.yml/badge.svg)](https://github.com/SBNAV/walk-forward-validator/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Strategy-agnostic walk-forward validation framework in Python for evaluating time-series trading signals across non-overlapping out-of-sample (OOS) folds, with explicit temporal boundary enforcement, transaction cost deduction, and per-regime OOS performance stratification.

## Core Guarantees

- **Strict IS/OOS Isolation (`LookForwardBiasGuard`):** Wraps in-sample slices and enforces integer index boundaries so signal calibration cannot read beyond the IS cutoff.
- **Frozen Parameter Transfer:** Normalization statistics (`mean`, `std`) are estimated strictly on each in-sample window and applied forward to the subsequent out-of-sample window.
- **Non-Overlapping OOS Evaluation:** Concatenates OOS trade returns across folds with configurable round-trip transaction costs (`cost_bps`) and minimum trade counts per fold (`min_trades`).
- **Regime Stratification:** Aggregates OOS Sharpe ratio, active hit rate, and sample size separately across market volatility regimes when a `regime` column is supplied.

## Quickstart

```bash
pip install -r requirements.txt
python walk_forward_validator.py
```

## Library Usage

```python
from walk_forward_validator import WalkForwardValidator, WFVConfig

cfg = WFVConfig(
    is_window=252,
    oos_window=63,
    min_trades=20,
    cost_bps=0.5,
)
validator = WalkForwardValidator(cfg)

# df requires ['close', 'fwd_ret'] and optional 'regime'
# strategy_fn(is_df) -> pd.Series of signals aligned to is_df.index
result = validator.run(df, strategy_fn=my_signal_fn)
print(result.summary())
```

## Running Tests

```bash
pytest tests/ -v --cov=walk_forward_validator --cov-report=term-missing
```

## Notes

- The built-in CLI demo uses a synthetic SPX-like price generator and a simple momentum rule strictly to demonstrate fold mechanics and the pass/fail verdict (the synthetic demo intentionally fails the 60% fold-pass threshold).
- In the synthetic test fixture, regime labels are assigned via full-sample volatility quantiles for simplicity; in production research, supply strictly point-in-time regime labels (e.g., from `volatility-regime-classifier`).

## License

MIT
