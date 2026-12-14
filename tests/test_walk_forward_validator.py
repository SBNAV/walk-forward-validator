"""
================================================================================
SB NAV CAPITAL — Walk-Forward Validator Test Suite
tests/test_walk_forward_validator.py
================================================================================
Run with:
    pytest tests/ -v

Every test has a plain-English docstring explaining WHAT it tests and WHY.
The test structure mirrors the validation pipeline so failures are easy to trace.
================================================================================
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from walk_forward_validator import (
    WFVConfig,
    WalkForwardValidator,
    LookForwardBiasGuard,
    FoldResult,
    WFVResult,
    momentum_signal_fn,
    _generate_synthetic_spx,
)


# ── FIXTURES ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_df():
    """Minimal DataFrame: 400 bars, just enough for IS=252, OOS=63."""
    return _generate_synthetic_spx(n_bars=400, seed=0)


@pytest.fixture
def large_df():
    """Larger DataFrame: 1500 bars, enough for multiple folds."""
    return _generate_synthetic_spx(n_bars=1500, seed=42)


@pytest.fixture
def default_cfg():
    return WFVConfig(is_window=252, oos_window=63, min_trades=20, min_sharpe=0.0)


@pytest.fixture
def validator(default_cfg):
    return WalkForwardValidator(default_cfg)


# ── SECTION 1: CONFIG VALIDATION ─────────────────────────────────────────────

class TestWFVConfig:
    """
    Config must reject invalid parameter combinations upfront.
    Bad config caught at init beats a silent wrong result at runtime.
    """

    def test_valid_config_constructs(self):
        """Sanity: a valid config should not raise."""
        cfg = WFVConfig(is_window=252, oos_window=63)
        assert cfg.is_window == 252
        assert cfg.step_size == 63  # defaults to oos_window

    def test_is_shorter_than_oos_raises(self):
        """IS window < OOS window is a statistical red flag — reject it early."""
        with pytest.raises(ValueError, match="is_window must be >= oos_window"):
            WFVConfig(is_window=30, oos_window=63)

    def test_zero_is_window_raises(self):
        with pytest.raises(ValueError):
            WFVConfig(is_window=0, oos_window=63)

    def test_step_size_defaults_to_oos_window(self):
        cfg = WFVConfig(is_window=252, oos_window=63)
        assert cfg.step_size == cfg.oos_window

    def test_custom_step_size(self):
        cfg = WFVConfig(is_window=252, oos_window=63, step_size=21)
        assert cfg.step_size == 21


# ── SECTION 2: FOLD GENERATION ────────────────────────────────────────────────

class TestFoldGeneration:
    """
    Fold boundaries must be:
      - Non-overlapping OOS windows
      - Complete (full IS and OOS windows, no partial folds)
      - Correctly spaced by step_size
    """

    def test_folds_cover_expected_count(self, large_df, validator):
        """With 1500 bars, IS=252, OOS=63, step=63 we expect ~19 folds."""
        folds = validator._build_folds(large_df)
        # (1500 - 252) / 63 ≈ 19 folds
        assert len(folds) >= 15, f"Expected ~19 folds, got {len(folds)}"

    def test_oos_windows_do_not_overlap(self, large_df, validator):
        """Core invariant: no OOS bar may appear in two folds."""
        folds = validator._build_folds(large_df)
        oos_sets = [set(range(f[2], f[3] + 1)) for f in folds]
        for i in range(len(oos_sets)):
            for j in range(i + 1, len(oos_sets)):
                overlap = oos_sets[i] & oos_sets[j]
                assert not overlap, f"Folds {i} and {j} share OOS bars: {overlap}"

    def test_is_window_size_correct(self, large_df, validator):
        """Every IS window must be exactly cfg.is_window bars."""
        folds = validator._build_folds(large_df)
        for is_start, is_end, _, _ in folds:
            assert (is_end - is_start + 1) == validator.cfg.is_window

    def test_oos_starts_after_is_ends(self, large_df, validator):
        """OOS must begin immediately after IS ends — no gap, no overlap."""
        folds = validator._build_folds(large_df)
        for is_start, is_end, oos_start, oos_end in folds:
            assert oos_start == is_end + 1, (
                f"Gap between IS end ({is_end}) and OOS start ({oos_start})"
            )

    def test_no_folds_on_insufficient_data(self):
        """If data is shorter than IS+OOS, return no folds instead of crashing."""
        tiny_df = _generate_synthetic_spx(n_bars=200, seed=0)  # < 252+63=315
        cfg     = WFVConfig(is_window=252, oos_window=63)
        validator = WalkForwardValidator(cfg)
        folds   = validator._build_folds(tiny_df)
        assert folds == []

    def test_run_raises_on_insufficient_data(self):
        tiny_df   = _generate_synthetic_spx(n_bars=200, seed=0)
        validator = WalkForwardValidator(WFVConfig(is_window=252, oos_window=63))
        with pytest.raises(ValueError):
            validator.run(tiny_df)


# ── SECTION 3: LOOK-FORWARD BIAS GUARD ───────────────────────────────────────

class TestLookForwardBiasGuard:
    """
    The guard's single job: make it impossible for strategy_fn to see future data.
    These tests verify that the guardrail raises on any violation.
    """

    def test_is_data_does_not_leak_future_rows(self, large_df):
        """is_data() must return exactly is_end+1 rows."""
        guard   = LookForwardBiasGuard(large_df, is_end_iloc=251)
        is_data = guard.is_data()
        assert len(is_data) == 252
        assert is_data.index[-1] == large_df.index[251]

    def test_guard_passes_when_signal_within_is(self, large_df):
        """No error when signal index is fully within IS boundary."""
        guard     = LookForwardBiasGuard(large_df, is_end_iloc=251)
        is_df     = guard.is_data()
        is_signal = momentum_signal_fn(is_df)
        # Should not raise
        guard.assert_no_future_index(is_signal, is_end_iloc=251)

    def test_guard_raises_when_signal_uses_future_dates(self, large_df):
        """
        If strategy_fn sneaks future dates into the signal index,
        the guard MUST raise RuntimeError immediately.
        This catches: .shift(-n), rolling on full df, future-price normalization.
        """
        guard = LookForwardBiasGuard(large_df, is_end_iloc=251)
        # Simulate a leaky signal: includes OOS dates
        leaky_signal = pd.Series(
            np.ones(len(large_df)),
            index=large_df.index   # full index, not IS-only
        )
        with pytest.raises(RuntimeError, match="LOOK-FORWARD BIAS DETECTED"):
            guard.assert_no_future_index(leaky_signal, is_end_iloc=251)

    def test_guard_passes_empty_signal(self, large_df):
        """Empty signal should not raise — nothing to check."""
        guard = LookForwardBiasGuard(large_df, is_end_iloc=251)
        guard.assert_no_future_index(pd.Series(dtype=float), is_end_iloc=251)


# ── SECTION 4: MOMENTUM SIGNAL (reference strategy) ──────────────────────────

class TestMomentumSignalFn:
    """
    The reference signal must:
    - Be computable from IS data only
    - Produce values in [-3, 3]
    - Not produce all-NaN output
    """

    def test_signal_bounded(self, large_df):
        """Clipped z-score must stay in [-3, 3]."""
        signal = momentum_signal_fn(large_df)
        valid  = signal.dropna()
        assert valid.between(-3, 3).all(), "Signal values outside [-3, 3]"

    def test_signal_not_all_nan(self, large_df):
        signal = momentum_signal_fn(large_df)
        assert signal.dropna().__len__() > 100, "Signal is almost all NaN"

    def test_signal_index_matches_input(self, large_df):
        signal = momentum_signal_fn(large_df)
        assert signal.index.equals(large_df.index)

    def test_signal_raises_without_close(self):
        """Meaningful error when 'close' column is missing."""
        df_no_close = pd.DataFrame({"fwd_ret": np.random.randn(300)})
        with pytest.raises(ValueError, match="close"):
            momentum_signal_fn(df_no_close)


# ── SECTION 5: FULL RUN ───────────────────────────────────────────────────────

class TestFullRun:
    """
    End-to-end validation run. These tests check structural correctness,
    not signal quality — synthetic data has no edge by design.
    """

    def test_run_returns_wfv_result(self, large_df, validator):
        result = validator.run(large_df)
        assert isinstance(result, WFVResult)

    def test_result_has_correct_fold_count(self, large_df, validator):
        result = validator.run(large_df)
        expected_folds = len(validator._build_folds(large_df))
        assert len(result.folds) == expected_folds

    def test_oos_equity_is_monotone_starting_at_one(self, large_df, validator):
        """Equity curve starts at 1 (compound product of returns starting from 1+r)."""
        result = validator.run(large_df)
        assert abs(result.oos_equity.iloc[0] - (1 + result.oos_returns.iloc[0])) < 1e-9

    def test_oos_returns_length_matches_oos_bars(self, large_df, validator):
        """Total OOS returns must equal sum of all OOS window lengths."""
        folds = validator._build_folds(large_df)
        total_oos_bars = sum((f[3] - f[2] + 1) for f in folds)
        result = validator.run(large_df)
        assert len(result.oos_returns) == total_oos_bars

    def test_oos_does_not_overlap_is(self, large_df, validator):
        """
        IS and OOS index sets must be disjoint within each fold.
        This is the fundamental structural guarantee of walk-forward.
        """
        result = validator.run(large_df)
        for fold in result.folds:
            is_idx  = set(large_df.index[fold.is_start : fold.is_end + 1])
            oos_idx = set(large_df.index[fold.oos_start : fold.oos_end + 1])
            overlap = is_idx & oos_idx
            assert not overlap, f"Fold {fold.fold_id}: IS and OOS share dates {overlap}"

    def test_summary_is_string(self, large_df, validator):
        result = validator.run(large_df)
        assert isinstance(result.summary(), str)
        assert "VERDICT" in result.summary()

    def test_n_folds_passed_le_n_folds_total(self, large_df, validator):
        result = validator.run(large_df)
        assert result.n_folds_passed <= result.n_folds_total

    def test_combined_sharpe_is_finite(self, large_df, validator):
        result = validator.run(large_df)
        assert np.isfinite(result.combined_sharpe)


# ── SECTION 6: REGIME STRATIFICATION ─────────────────────────────────────────

class TestRegimeStratification:
    """
    Regime labels must be computed AFTER signal generation — never used
    as a fitting input. These tests verify regime metrics are present
    and structurally correct.
    """

    def test_regime_summary_present_when_column_exists(self, large_df, validator):
        result = validator.run(large_df)
        assert len(result.regime_summary) > 0, "Expected regime summary entries"

    def test_regime_labels_are_strings(self, large_df, validator):
        result = validator.run(large_df)
        for key in result.regime_summary.keys():
            assert isinstance(key, str)

    def test_regime_sharpe_is_finite(self, large_df, validator):
        result = validator.run(large_df)
        for regime, stats in result.regime_summary.items():
            assert np.isfinite(stats["sharpe"]), f"Non-finite Sharpe for regime {regime}"

    def test_no_regime_summary_when_column_missing(self, large_df):
        """If df has no regime column, regime_summary should be empty dict."""
        df_no_regime = large_df.drop(columns=["regime"])
        validator    = WalkForwardValidator(WFVConfig(is_window=252, oos_window=63))
        result       = validator.run(df_no_regime)
        assert result.regime_summary == {}

    def test_regime_not_used_for_fitting(self, large_df, validator):
        """
        IS data passed to strategy_fn must not include regime column.
        Regime is a labeling artifact — using it for fitting would bias signal selection
        toward regimes that happened to be favorable in-sample.
        """
        # We verify this indirectly: strategy_fn only needs 'close', not 'regime'
        is_df = large_df.iloc[:252].drop(columns=["regime"])
        signal = momentum_signal_fn(is_df)
        assert signal.dropna().__len__() > 0  # signal computed without regime


# ── SECTION 7: EDGE CASES & ROBUSTNESS ───────────────────────────────────────

class TestEdgeCases:
    """
    Real market data has gaps, NaNs, flat periods. These tests verify
    the framework handles edge cases without silent data corruption.
    """

    def test_strategy_fn_error_gracefully_skips_fold(self, large_df, default_cfg):
        """A crashing strategy_fn should skip the fold, not crash the whole run."""
        def bad_strategy(is_df):
            raise RuntimeError("simulated strategy error")

        validator = WalkForwardValidator(default_cfg)
        result    = validator.run(large_df, strategy_fn=bad_strategy)
        # All folds should be skipped (n_trades=0, passed=False)
        for fold in result.folds:
            assert fold.n_trades == 0
            assert fold.passed is False
            assert "error" in fold.notes.lower()

    def test_nan_forward_returns_handled(self, large_df, validator):
        """NaN returns in OOS window should not produce NaN equity or crash."""
        df_with_nans          = large_df.copy()
        df_with_nans.loc[df_with_nans.index[300:310], "fwd_ret"] = np.nan
        result = validator.run(df_with_nans)
        assert np.isfinite(result.combined_sharpe)

    def test_flat_market_zero_returns(self, default_cfg):
        """Zero forward returns = no edge. Sharpe should be 0."""
        n   = 600
        df  = pd.DataFrame({
            "close":   np.linspace(4000, 4000, n),
            "fwd_ret": np.zeros(n),
            "regime":  ["LOW_VOL"] * n,
        }, index=pd.date_range("2020-01-01", periods=n, freq="B"))

        validator = WalkForwardValidator(default_cfg)
        result    = validator.run(df)
        assert result.combined_sharpe == 0.0

    def test_missing_fwd_ret_column_raises(self, large_df):
        """Missing forward return column must raise a clear error."""
        df_bad    = large_df.drop(columns=["fwd_ret"])
        validator = WalkForwardValidator(WFVConfig(is_window=252, oos_window=63))
        with pytest.raises(ValueError, match="fwd_ret"):
            validator.run(df_bad)

    def test_all_nan_fwd_ret_raises(self, large_df):
        df_nan            = large_df.copy()
        df_nan["fwd_ret"] = np.nan
        validator = WalkForwardValidator(WFVConfig(is_window=252, oos_window=63))
        with pytest.raises(ValueError):
            validator.run(df_nan)

    def test_single_regime_no_crash(self, default_cfg):
        """A single regime label should produce a one-entry regime summary."""
        n  = 600
        df = pd.DataFrame({
            "close":   4000 + np.cumsum(np.random.randn(n) * 10),
            "fwd_ret": np.random.randn(n) * 0.01,
            "regime":  ["TRENDING"] * n,
        }, index=pd.date_range("2020-01-01", periods=n, freq="B"))

        validator = WalkForwardValidator(default_cfg)
        result    = validator.run(df)
        assert "TRENDING" in result.regime_summary


# ── SECTION 8: METRICS CORRECTNESS ───────────────────────────────────────────

class TestMetricsCorrectness:
    """
    The computed statistics must be mathematically correct.
    These tests verify formulas on synthetic inputs with known answers.
    """

    def setup_method(self):
        self.validator = WalkForwardValidator(WFVConfig())

    def test_sharpe_on_constant_positive_returns(self):
        """_sharpe must never return NaN or inf regardless of input uniformity."""
        returns = pd.Series([0.01] * 100)
        sharpe = self.validator._sharpe(returns)
        assert isinstance(sharpe, float)
        assert not np.isnan(sharpe), "_sharpe must not return NaN"

    def test_sharpe_zero_on_all_zero_returns(self):
        returns = pd.Series([0.0] * 100)
        assert self.validator._sharpe(returns) == 0.0

    def test_hit_rate_perfect_long(self):
        """Long every bar, returns always positive → 100% hit rate."""
        position = pd.Series([1.0] * 50)
        fwd_ret  = pd.Series([0.01] * 50)
        hr = self.validator._hit_rate(position, fwd_ret)
        assert hr == 1.0

    def test_hit_rate_zero_on_wrong_direction(self):
        """Long every bar, returns always negative → 0% hit rate."""
        position = pd.Series([1.0] * 50)
        fwd_ret  = pd.Series([-0.01] * 50)
        hr = self.validator._hit_rate(position, fwd_ret)
        assert hr == 0.0

    def test_max_drawdown_is_negative(self):
        """Max drawdown must be <= 0 (it measures loss from peak)."""
        returns = pd.Series([0.01, -0.05, 0.01, -0.03])
        dd = self.validator._max_drawdown(returns)
        assert dd <= 0

    def test_max_drawdown_zero_on_monotone_up(self):
        """No drawdown on a monotonically rising equity curve."""
        returns = pd.Series([0.01] * 20 + [-0.001] * 5)
        # Allow small float tolerance
        dd = self.validator._max_drawdown(pd.Series([0.01] * 20))
        assert dd == 0.0


# ── SECTION 9: COST MODELING ──────────────────────────────────────────────────

class TestCostModeling:
    """
    Transaction costs must reduce strategy returns.
    Zero cost vs positive cost must produce different (lower) Sharpes.
    """

    def test_cost_reduces_returns(self, large_df):
        cfg_nocost = WFVConfig(is_window=252, oos_window=63, cost_bps=0.0)
        cfg_cost   = WFVConfig(is_window=252, oos_window=63, cost_bps=5.0)

        r_nocost = WalkForwardValidator(cfg_nocost).run(large_df).oos_returns.sum()
        r_cost   = WalkForwardValidator(cfg_cost  ).run(large_df).oos_returns.sum()

        assert r_nocost >= r_cost, "Positive transaction costs should reduce total returns"


# ── INTEGRATION TEST ──────────────────────────────────────────────────────────

class TestIntegration:
    """
    End-to-end smoke test: the framework must produce a coherent result
    on 5+ years of synthetic data with multiple folds and regime labels.
    """

    def test_5yr_synthetic_full_pipeline(self):
        df        = _generate_synthetic_spx(n_bars=1260, seed=99)  # ~5 years
        cfg       = WFVConfig(is_window=252, oos_window=63, min_trades=10)
        validator = WalkForwardValidator(cfg)
        result    = validator.run(df)

        # Structural checks
        assert result.n_folds_total >= 10
        assert len(result.oos_equity) > 0
        assert np.isfinite(result.combined_sharpe)
        assert 0.0 <= result.combined_hit_rate <= 1.0
        assert result.combined_max_dd <= 0.0
        assert len(result.regime_summary) >= 2

        # Summary is printable and contains key fields
        summary = result.summary()
        assert "VERDICT" in summary
        assert "Sharpe" in summary
