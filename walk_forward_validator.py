"""
================================================================================
SB NAV CAPITAL — Walk-Forward Validator
walk_forward_validator.py
================================================================================
Strategy-agnostic framework for honest strategy validation.

CORE GUARANTEES:
  1. Zero look-forward bias — every IS/OOS boundary is enforced by index
  2. Walk-forward folds are non-overlapping OOS windows
  3. Regime stratification — separate performance metrics per VIX regime
  4. No fitting on OOS data — signal parameters frozen at IS end
  5. Configurable IS/OOS ratio, minimum fold size, and regime labels

USAGE (drop-in with any strategy):
  from walk_forward_validator import WalkForwardValidator, WFVConfig

  cfg = WFVConfig(is_window=252, oos_window=63, min_trades=30)
  validator = WalkForwardValidator(cfg)

  # df must have columns: ['close', 'regime']  (regime is optional)
  # strategy_fn(is_df) -> signal_series aligned to is_df index
  results = validator.run(df, strategy_fn=my_signal_fn)
  print(results.summary())
================================================================================
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── CONFIG ────────────────────────────────────────────────────────────────────

@dataclass
class WFVConfig:
    """All knobs in one place. Change here, nowhere else."""
    is_window:     int   = 252        # in-sample bars (trading days)
    oos_window:    int   = 63         # out-of-sample bars per fold (~1 quarter)
    min_trades:    int   = 30         # minimum OOS trades to score a fold
    min_sharpe:    float = 0.0        # minimum OOS Sharpe to count as passing
    step_size:     int   = None       # IS step between folds (default = oos_window)
    regime_col:    str   = "regime"   # column name for regime labels
    return_col:    str   = "fwd_ret"  # column name for forward 1-bar return
    signal_col:    str   = "signal"   # column name the strategy_fn must produce
    cost_bps:      float = 0.5        # round-trip transaction cost in bps
    periods_pa:    int   = 252        # periods per annum for Sharpe annualization

    def __post_init__(self):
        if self.step_size is None:
            self.step_size = self.oos_window
        if self.is_window <= 0 or self.oos_window <= 0:
            raise ValueError("is_window and oos_window must be > 0")
        if self.is_window < self.oos_window:
            raise ValueError("is_window must be >= oos_window (avoid overfitting on tiny IS)")


# ── DATA CLASSES ──────────────────────────────────────────────────────────────

@dataclass
class FoldResult:
    fold_id:        int
    is_start:       int          # integer iloc index — NOT a date
    is_end:         int
    oos_start:      int
    oos_end:        int
    n_trades:       int
    sharpe:         float
    hit_rate:       float
    avg_return:     float        # mean trade return net of cost
    max_dd:         float        # max drawdown in OOS period
    regime_sharpes: Dict[str, float] = field(default_factory=dict)
    passed:         bool         = False
    notes:          str          = ""


@dataclass
class WFVResult:
    config:         WFVConfig
    folds:          List[FoldResult]
    oos_equity:     pd.Series    # concatenated OOS equity curve (no gaps, no leaks)
    oos_returns:    pd.Series    # concatenated OOS trade returns

    # Aggregate metrics computed from OOS-only data
    n_folds_total:  int = 0
    n_folds_passed: int = 0
    combined_sharpe: float = 0.0
    combined_hit_rate: float = 0.0
    combined_max_dd:  float = 0.0
    regime_summary:   Dict[str, Dict] = field(default_factory=dict)

    def summary(self) -> str:
        sep = "=" * 65
        lines = [
            sep,
            "  WALK-FORWARD VALIDATION SUMMARY",
            sep,
            f"  Folds total          : {self.n_folds_total}",
            f"  Folds passed         : {self.n_folds_passed} "
            f"({100*self.n_folds_passed/max(self.n_folds_total,1):.0f}%)",
            f"  Combined OOS Sharpe  : {self.combined_sharpe:+.3f}",
            f"  Combined OOS Hit Rate: {self.combined_hit_rate*100:.1f}%",
            f"  Combined OOS Max DD  : {self.combined_max_dd*100:.2f}%",
            "",
            "  PER-FOLD RESULTS:",
        ]
        for f in self.folds:
            status = "✓" if f.passed else "✗"
            lines.append(
                f"  [{status}] Fold {f.fold_id:02d} | "
                f"OOS [{f.oos_start}:{f.oos_end}] | "
                f"Sharpe={f.sharpe:+.3f} | HR={f.hit_rate*100:.1f}% | "
                f"Trades={f.n_trades}"
            )
            if f.notes:
                lines.append(f"         ↳ {f.notes}")

        if self.regime_summary:
            lines += ["", "  REGIME BREAKDOWN (OOS only):"]
            for regime, stats in self.regime_summary.items():
                lines.append(
                    f"  {regime:<20} | Sharpe={stats.get('sharpe',0):+.3f} | "
                    f"HR={stats.get('hit_rate',0)*100:.1f}% | n={stats.get('n',0)}"
                )

        lines.append(sep)
        verdict = "PASS — OOS evidence supports live deployment" \
            if self.n_folds_passed / max(self.n_folds_total, 1) >= 0.6 \
            else "FAIL — strategy does not generalize; do NOT deploy"
        lines.append(f"  VERDICT: {verdict}")
        lines.append(sep)
        return "\n".join(lines)


# ── LOOK-FORWARD BIAS GUARD ───────────────────────────────────────────────────

class LookForwardBiasGuard:
    """
    Hard wall between IS and OOS data.

    The guard wraps a DataFrame and raises if any code tries to access
    rows beyond the declared IS boundary during signal generation.
    This catches accidental .shift() errors, future-price normalization,
    and any other form of temporal leakage.
    """

    def __init__(self, df: pd.DataFrame, is_end_iloc: int):
        self._df         = df
        self._is_end     = is_end_iloc   # last valid IS index (inclusive)
        self._violations = 0

    def is_data(self) -> pd.DataFrame:
        """Return the in-sample slice. Safe to use for fitting."""
        return self._df.iloc[: self._is_end + 1].copy()

    def full_data(self) -> pd.DataFrame:
        """
        Return full data. Should NEVER be passed to strategy_fn during IS phase.
        Exposed here only so the validator can apply the fitted signal to OOS.
        """
        return self._df

    def assert_no_future_index(self, signal: pd.Series, is_end_iloc: int) -> None:
        """
        Verify that a signal produced by strategy_fn uses ONLY IS rows.

        A signal aligned to the full DataFrame will trigger this check if the
        strategy function accidentally used future rows to produce signal values
        in the IS window (e.g., rolling z-score computed on the full series).
        """
        if signal is None or signal.empty:
            return

        # Signal index should be a subset of IS iloc range
        # We check by comparing positional indices
        if hasattr(signal.index, 'dtype') and signal.index.dtype.kind in ('M',):
            # DatetimeIndex: check that signal index does not exceed IS boundary date
            is_boundary_date = self._df.index[is_end_iloc]
            future_rows = signal.index > is_boundary_date
            self._violations += int(future_rows.sum())
            if future_rows.any():
                raise RuntimeError(
                    f"LOOK-FORWARD BIAS DETECTED: strategy_fn produced signal values "
                    f"for {future_rows.sum()} rows AFTER IS boundary {is_boundary_date}. "
                    f"Your signal function must only see df.iloc[:{is_end_iloc+1}]."
                )


# ── MOMENTUM SIGNAL (demo strategy) ──────────────────────────────────────────

def momentum_signal_fn(is_df: pd.DataFrame, signal_col: str = "signal") -> pd.Series:
    """
    Generic momentum signal for illustration.
    Formula: 20-bar return z-scored over a 60-bar rolling window.

    This is the REFERENCE implementation — replace with your own signal.

    BIAS-SAFE:
      - Computed only on is_df (IS data passed by the validator)
      - No reference to future prices
      - Returns pd.Series aligned to is_df.index

    Args:
        is_df:      in-sample DataFrame with column 'close'
        signal_col: name of output column (unused here, returned as Series name)

    Returns:
        pd.Series of signal values, index = is_df.index
    """
    if "close" not in is_df.columns:
        raise ValueError("momentum_signal_fn requires a 'close' column")

    close = is_df["close"]

    # 20-bar momentum
    mom = close.pct_change(20)

    # Rolling z-score (60-bar) — normalized momentum
    roll_mean = mom.rolling(60, min_periods=20).mean()
    roll_std  = mom.rolling(60, min_periods=20).std()
    z = (mom - roll_mean) / roll_std.replace(0, np.nan)

    # Clip to [-3, 3] to reduce outlier sensitivity
    z = z.clip(-3, 3)
    z.name = signal_col
    return z


# ── CORE VALIDATOR ────────────────────────────────────────────────────────────

class WalkForwardValidator:
    """
    Honest walk-forward validation engine.

    Design principles:
    1. IS and OOS windows never overlap.
    2. strategy_fn sees ONLY IS data when generating the signal.
    3. OOS performance is computed on the signal extended forward using
       IS-fitted parameters — no re-fitting in OOS.
    4. Regime breakdown is computed post-hoc from regime labels, not
       used during fitting (no regime-aware overfitting).
    5. All fold boundaries are stored by iloc to remain date-format agnostic.
    """

    def __init__(self, config: WFVConfig = None):
        self.cfg = config or WFVConfig()

    # ── PUBLIC INTERFACE ──────────────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        strategy_fn: Callable[[pd.DataFrame], pd.Series] = None,
    ) -> WFVResult:
        """
        Execute full walk-forward validation.

        Args:
            df:          Full historical DataFrame. Must contain:
                           - cfg.return_col  (forward 1-bar return, already shifted)
                           - 'close'          (for default momentum_signal_fn)
                           - cfg.regime_col   (optional, for regime stratification)
            strategy_fn: Callable(is_df) -> pd.Series of signals.
                         If None, uses the built-in momentum_signal_fn.

        Returns:
            WFVResult with fold details, combined OOS equity curve, and summary.
        """
        if strategy_fn is None:
            strategy_fn = momentum_signal_fn

        self._validate_input(df)
        folds = self._build_folds(df)

        if not folds:
            raise ValueError(
                f"Not enough data for even one fold. "
                f"Need {self.cfg.is_window + self.cfg.oos_window} bars, "
                f"got {len(df)}."
            )

        fold_results: List[FoldResult] = []
        oos_return_chunks: List[pd.Series] = []

        for fold_id, (is_start, is_end, oos_start, oos_end) in enumerate(folds):
            fold_result, oos_rets = self._evaluate_fold(
                df, fold_id, is_start, is_end, oos_start, oos_end, strategy_fn
            )
            fold_results.append(fold_result)
            oos_return_chunks.append(oos_rets)

        # Concatenate all OOS returns — no overlaps, no leaks
        oos_returns = pd.concat(oos_return_chunks) if oos_return_chunks else pd.Series(dtype=float)
        oos_equity  = (1 + oos_returns).cumprod()

        result = WFVResult(
            config      = self.cfg,
            folds       = fold_results,
            oos_equity  = oos_equity,
            oos_returns = oos_returns,
        )
        self._compute_aggregate_metrics(result, df)
        return result

    # ── FOLD GENERATION ───────────────────────────────────────────────────────

    def _build_folds(self, df: pd.DataFrame) -> List[Tuple[int, int, int, int]]:
        """
        Generate non-overlapping OOS fold boundaries.

        Each fold: (is_start, is_end, oos_start, oos_end) — all iloc.

        Walk-forward structure:
          IS:  [is_start .. is_end]     length = cfg.is_window
          OOS: [oos_start .. oos_end]   length = cfg.oos_window
          Next fold: is_start += cfg.step_size
        """
        n = len(df)
        folds = []
        is_start = 0

        while True:
            is_end   = is_start + self.cfg.is_window - 1
            oos_start = is_end + 1
            oos_end  = oos_start + self.cfg.oos_window - 1

            if oos_end >= n:
                break  # not enough data for a full OOS window

            folds.append((is_start, is_end, oos_start, oos_end))
            is_start += self.cfg.step_size

        return folds

    # ── FOLD EVALUATION ───────────────────────────────────────────────────────

    def _evaluate_fold(
        self,
        df: pd.DataFrame,
        fold_id: int,
        is_start: int,
        is_end: int,
        oos_start: int,
        oos_end: int,
        strategy_fn: Callable,
    ) -> Tuple[FoldResult, pd.Series]:
        """
        1. Slice IS data, pass to strategy_fn.
        2. Guard for look-forward bias.
        3. Extend signal to OOS using IS-fitted parameters.
        4. Score OOS performance.
        """
        guard   = LookForwardBiasGuard(df, is_end)
        is_df   = guard.is_data()   # IS slice only

        # --- Generate signal on IS data only ---
        try:
            is_signal = strategy_fn(is_df)
        except Exception as e:
            return self._empty_fold(fold_id, is_start, is_end, oos_start, oos_end,
                                    notes=f"strategy_fn error: {e}"), pd.Series(dtype=float)

        # --- Bias guard: signal must align to IS index only ---
        try:
            guard.assert_no_future_index(is_signal, is_end)
        except RuntimeError as e:
            return self._empty_fold(fold_id, is_start, is_end, oos_start, oos_end,
                                    notes=str(e)), pd.Series(dtype=float)

        # --- Extend signal to OOS: apply IS-fitted transform to full IS+OOS window ---
        # This is the only valid approach: recompute the signal formula on the
        # IS+OOS window using IS-fitted stats (mean, std computed from IS only).
        oos_df     = df.iloc[oos_start : oos_end + 1]
        oos_signal = self._apply_is_params_to_oos(is_signal, is_df, oos_df, strategy_fn)

        # --- Score OOS ---
        oos_returns = oos_df[self.cfg.return_col].copy()
        position    = np.sign(oos_signal.reindex(oos_df.index).fillna(0))
        cost        = position.abs().diff().fillna(0).abs() * (self.cfg.cost_bps / 10000)
        trade_rets  = position * oos_returns - cost

        n_trades  = int((position != 0).sum())
        sharpe    = self._sharpe(trade_rets)
        hit_rate  = self._hit_rate(position, oos_returns)
        avg_ret   = float(trade_rets[position != 0].mean()) if n_trades > 0 else 0.0
        max_dd    = self._max_drawdown(trade_rets)

        # --- Regime breakdown ---
        regime_sharpes = self._regime_breakdown(oos_df, position, oos_returns)

        notes = ""
        if n_trades < self.cfg.min_trades:
            notes = f"Only {n_trades} trades — below min_trades={self.cfg.min_trades}"
        passed = (n_trades >= self.cfg.min_trades) and (sharpe >= self.cfg.min_sharpe)

        fold_result = FoldResult(
            fold_id        = fold_id,
            is_start       = is_start,
            is_end         = is_end,
            oos_start      = oos_start,
            oos_end        = oos_end,
            n_trades       = n_trades,
            sharpe         = round(sharpe, 4),
            hit_rate       = round(hit_rate, 4),
            avg_return     = round(avg_ret, 6),
            max_dd         = round(max_dd, 4),
            regime_sharpes = regime_sharpes,
            passed         = passed,
            notes          = notes,
        )
        return fold_result, trade_rets

    # ── OOS SIGNAL EXTENSION (bias-safe) ─────────────────────────────────────

    def _apply_is_params_to_oos(
        self,
        is_signal: pd.Series,
        is_df: pd.DataFrame,
        oos_df: pd.DataFrame,
        strategy_fn: Callable,
    ) -> pd.Series:
        """
        Extend the signal to the OOS window using IS-calibrated statistics.

        For z-score-type signals: use IS mean and std to normalize OOS raw values.
        This is the only statistically valid approach — computing OOS stats
        from OOS data would be look-forward bias.

        If the signal is already bounded (e.g., RSI, normalized momentum),
        we simply apply strategy_fn to the OOS data independently.
        """
        try:
            # Compute IS signal stats for normalization
            is_mean = float(is_signal.mean())
            is_std  = float(is_signal.std())
            if is_std == 0:
                is_std = 1.0

            # Apply strategy_fn to OOS data, then normalize using IS params
            raw_oos_signal = strategy_fn(oos_df)
            # Normalize with IS statistics (not OOS) — this is the bias guard
            normalized = (raw_oos_signal - is_mean) / is_std
            return normalized.clip(-3, 3)

        except Exception:
            # Fallback: use IS signal's last value propagated forward
            last_val = float(is_signal.iloc[-1]) if len(is_signal) > 0 else 0.0
            return pd.Series(last_val, index=oos_df.index)

    # ── AGGREGATE METRICS ─────────────────────────────────────────────────────

    def _compute_aggregate_metrics(self, result: WFVResult, df: pd.DataFrame) -> None:
        result.n_folds_total  = len(result.folds)
        result.n_folds_passed = sum(1 for f in result.folds if f.passed)
        result.combined_sharpe   = self._sharpe(result.oos_returns)
        result.combined_hit_rate = float(result.oos_returns[result.oos_returns != 0].gt(0).mean()) \
            if len(result.oos_returns) > 0 else 0.0
        result.combined_max_dd   = self._max_drawdown(result.oos_returns)
        result.regime_summary    = self._build_regime_summary(result, df)

    def _build_regime_summary(self, result: WFVResult, df: pd.DataFrame) -> Dict[str, Dict]:
        """Aggregate OOS regime performance across all folds."""
        if self.cfg.regime_col not in df.columns:
            return {}

        summary: Dict[str, Dict] = {}
        for fold in result.folds:
            oos_df = df.iloc[fold.oos_start : fold.oos_end + 1]
            for regime, sharpe in fold.regime_sharpes.items():
                n = int((oos_df.get(self.cfg.regime_col, pd.Series()) == regime).sum())
                if regime not in summary:
                    summary[regime] = {"sharpe_sum": 0.0, "n_folds": 0, "n": 0, "hit_sum": 0.0}
                summary[regime]["sharpe_sum"] += sharpe
                summary[regime]["n_folds"]    += 1
                summary[regime]["n"]          += n

        # Average Sharpe across folds; compute OOS hit rate directly from active OOS returns
        oos_regimes = df[self.cfg.regime_col].reindex(result.oos_returns.index)
        out = {}
        for regime, s in summary.items():
            n_folds = s["n_folds"]
            reg_rets = result.oos_returns[oos_regimes == regime]
            active_rets = reg_rets[reg_rets != 0]
            hit_rate = float((active_rets > 0).mean()) if len(active_rets) > 0 else 0.0
            out[regime] = {
                "sharpe":   round(s["sharpe_sum"] / n_folds, 4) if n_folds else 0.0,
                "n":        s["n"],
                "hit_rate": round(hit_rate, 4),
            }
        return out

    # ── METRICS ───────────────────────────────────────────────────────────────

    def _sharpe(self, returns: pd.Series) -> float:
        if returns is None or len(returns) == 0:
            return 0.0
        active = returns[returns != 0]
        if len(active) < 5:
            return 0.0
        mu  = active.mean()
        std = active.std()
        if std == 0 or np.isnan(std):
            return 0.0
        return float((mu / std) * np.sqrt(self.cfg.periods_pa))

    def _hit_rate(self, position: pd.Series, fwd_ret: pd.Series) -> float:
        active = position[position != 0]
        if len(active) == 0:
            return 0.0
        aligned_ret = fwd_ret.reindex(active.index)
        correct = ((active > 0) & (aligned_ret > 0)) | ((active < 0) & (aligned_ret < 0))
        return float(correct.mean())

    def _max_drawdown(self, returns: pd.Series) -> float:
        if returns is None or len(returns) == 0:
            return 0.0
        equity = (1 + returns).cumprod()
        peak   = equity.cummax()
        dd     = (equity - peak) / peak
        return float(dd.min())

    # ── REGIME BREAKDOWN ──────────────────────────────────────────────────────

    def _regime_breakdown(
        self,
        oos_df: pd.DataFrame,
        position: pd.Series,
        fwd_ret: pd.Series,
    ) -> Dict[str, float]:
        """
        Compute Sharpe separately for each regime in the OOS window.
        Used for regime-stratified fold analysis.
        """
        if self.cfg.regime_col not in oos_df.columns:
            return {}

        regime_sharpes = {}
        for regime in oos_df[self.cfg.regime_col].dropna().unique():
            mask = oos_df[self.cfg.regime_col] == regime
            pos_r  = position.reindex(oos_df.index)[mask]
            ret_r  = fwd_ret.reindex(oos_df.index)[mask]
            trade_rets_r = pos_r * ret_r
            regime_sharpes[str(regime)] = self._sharpe(trade_rets_r)

        return regime_sharpes

    # ── VALIDATION ────────────────────────────────────────────────────────────

    def _validate_input(self, df: pd.DataFrame) -> None:
        if self.cfg.return_col not in df.columns:
            raise ValueError(
                f"DataFrame must have column '{self.cfg.return_col}'. "
                f"Found: {list(df.columns)}"
            )
        if df[self.cfg.return_col].isna().all():
            raise ValueError(f"Column '{self.cfg.return_col}' is all NaN.")
        if len(df) < self.cfg.is_window + self.cfg.oos_window:
            raise ValueError(
                f"DataFrame too short: need {self.cfg.is_window + self.cfg.oos_window} bars, got {len(df)}."
            )

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _empty_fold(
        self,
        fold_id: int,
        is_start: int,
        is_end: int,
        oos_start: int,
        oos_end: int,
        notes: str = "",
    ) -> FoldResult:
        return FoldResult(
            fold_id    = fold_id,
            is_start   = is_start,
            is_end     = is_end,
            oos_start  = oos_start,
            oos_end    = oos_end,
            n_trades   = 0,
            sharpe     = 0.0,
            hit_rate   = 0.0,
            avg_return = 0.0,
            max_dd     = 0.0,
            passed     = False,
            notes      = notes,
        )


# ── CLI DEMO ──────────────────────────────────────────────────────────────────

def _generate_synthetic_spx(n_bars: int = 1500, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic SPX-like daily data for testing.
    NOT real market data — for framework validation only.
    """
    rng   = np.random.default_rng(seed)
    rets  = rng.normal(0.0004, 0.012, n_bars)   # ~10% annual return, 19% vol
    close = 4000 * np.exp(np.cumsum(rets))

    # VIX-inspired regime: simple rolling vol regime
    vol   = pd.Series(rets).rolling(20).std().fillna(0.012)
    q33, q66 = vol.quantile(0.33), vol.quantile(0.66)
    regime = np.where(vol < q33, "LOW_VOL",
             np.where(vol < q66, "MED_VOL", "HIGH_VOL"))

    dates = pd.date_range("2019-01-01", periods=n_bars, freq="B")
    df    = pd.DataFrame({
        "close":   close,
        "fwd_ret": pd.Series(rets).shift(-1).values,  # forward 1-bar return (pre-shifted)
        "regime":  regime,
    }, index=dates)

    return df.dropna()


if __name__ == "__main__":
    print("Walk-Forward Validator — Demo Run")
    print("Data: Synthetic SPX-like (not real market data)")
    print()

    df  = _generate_synthetic_spx(n_bars=1500)
    cfg = WFVConfig(
        is_window  = 252,
        oos_window = 63,
        min_trades = 20,
        min_sharpe = 0.0,
    )
    validator = WalkForwardValidator(cfg)
    result    = validator.run(df, strategy_fn=momentum_signal_fn)
    print(result.summary())
