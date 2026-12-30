"""falcon-bench: score every strategy on a frozen suite, so "better" is a number.

Falcon accumulates backtests, but each one runs on whatever window was current,
so no two runs compare and nothing can be said to have improved. This module
fixes the yardstick: a *suite* pins the symbols, the interval and the date
windows, and every bench run records the hash of the bars it actually loaded.
Rows are only ever compared when their suite and data hash match.

The north-star number is **net expectancy per trade, in basis points**, on the
suite's out-of-sample window. It is net of the engine's commission and
slippage (0.1% + 0.1% per side by default). A strategy with fewer than
``min_trades`` trades on the suite is reported as not valid rather than as a
number: tuning toward a handful of trades is curve-fitting noise, which is the
same floor the advisor uses before it spends a token.

Two modes:

* ``--suite FILE`` runs the real suite on market data (Massive flat files by
  default). Needs the usual data keys; meant for the nightly timer on the
  trading machine, never for CI.
* ``--synthetic`` runs the same harness on seeded, generated bars with two
  reference strategies. No keys, no network, fully deterministic. It exists to
  catch a broken engine, broken metrics or a broken harness on every change;
  its numbers say nothing about any real strategy.

Every run appends JSON Lines: one row per strategy plus one ``suite_summary``
row. ``--compare`` checks a run against an earlier one (a baseline) and exits
non-zero on a regression.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from falcon_core import metrics
from falcon_core.backtesting.engine import SimpleBacktestEngine
from falcon_core.backtesting.strategies.base import (
    BaseStrategy,
    Signal,
    SignalType,
    StrategyParams,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MIN_TRADES",
    "Suite",
    "SYNTHETIC_SUITE",
    "synthetic_bars",
    "reference_strategies",
    "data_hash",
    "score_strategy",
    "run_bench",
    "compare_runs",
    "read_rows",
    "write_rows",
]

#: Below this many trades a strategy's expectancy is not reported as a score.
#: Matches the advisor's data-sufficiency gate.
DEFAULT_MIN_TRADES = 30

ROW_SCHEMA = 1


# --------------------------------------------------------------------------
# Suite definition
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Suite:
    """A frozen benchmark: what to test on, so runs are comparable.

    Change any field and it is a different benchmark: bump ``version``.
    """

    name: str
    version: int
    symbols: Tuple[str, ...]
    interval: str
    windows: Dict[str, Tuple[str, str]]
    strategies: Tuple[str, ...] = ()
    source: str = "flatfiles"
    min_trades: int = DEFAULT_MIN_TRADES
    initial_capital: float = 100000.0
    commission: float = 0.001
    slippage: float = 0.001

    @property
    def label(self) -> str:
        return f"{self.name}@v{self.version}"

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Suite":
        windows = {
            key: (str(win["start"]), str(win["end"]))
            for key, win in (raw.get("windows") or {}).items()
        }
        if not windows:
            raise ValueError("suite has no windows")
        symbols = tuple(raw.get("symbols") or ())
        if not symbols:
            raise ValueError("suite has no symbols")
        return cls(
            name=str(raw["name"]),
            version=int(raw.get("version", 1)),
            symbols=symbols,
            interval=str(raw.get("interval", "5m")),
            windows=windows,
            strategies=tuple(raw.get("strategies") or ()),
            source=str(raw.get("source", "flatfiles")),
            min_trades=int(raw.get("min_trades", DEFAULT_MIN_TRADES)),
            initial_capital=float(raw.get("initial_capital", 100000.0)),
            commission=float(raw.get("commission", 0.001)),
            slippage=float(raw.get("slippage", 0.001)),
        )

    @classmethod
    def load(cls, path: str) -> "Suite":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


# --------------------------------------------------------------------------
# Synthetic data and reference strategies (the CI suite)
# --------------------------------------------------------------------------

SYNTHETIC_SUITE = Suite(
    name="synthetic",
    version=1,
    symbols=("SYNA", "SYNB", "SYNC"),
    interval="5m",
    windows={"oos": ("2026-01-05", "2026-03-27")},
    strategies=("bench_sma_cross", "bench_mean_revert"),
    source="synthetic",
)

_SYNTHETIC_SEEDS = {"SYNA": 101, "SYNB": 202, "SYNC": 303}
_EASTERN = "America/New_York"


def _weekdays(start: str, end: str) -> List[_dt.date]:
    day, stop, out = _dt.date.fromisoformat(start), _dt.date.fromisoformat(end), []
    while day <= stop:
        if day.weekday() < 5:
            out.append(day)
        day += _dt.timedelta(days=1)
    return out


def synthetic_bars(symbol: str, start: str, end: str, interval: str = "5m") -> pd.DataFrame:
    """Seeded 5-minute RTH bars for one synthetic symbol.

    A random walk whose drift switches between trending and mean-reverting
    regimes every few sessions, so both reference strategies get trades. Same
    symbol and dates always give the same bars, on any machine.
    """
    if interval != "5m":
        raise ValueError("synthetic bars are 5-minute only")
    seed = _SYNTHETIC_SEEDS.get(symbol, sum(map(ord, symbol)))
    rng = np.random.default_rng(seed)
    days = _weekdays(start, end)
    per_day = 78  # 09:30 to 15:55 ET, 5-minute bars

    stamps: List[pd.Timestamp] = []
    for day in days:
        open_ = pd.Timestamp(_dt.datetime.combine(day, _dt.time(9, 30)), tz=_EASTERN)
        stamps.extend(open_ + pd.Timedelta(minutes=5 * i) for i in range(per_day))

    n = len(stamps)
    regime = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=len(days) // 4 + 1), 4 * per_day)[:n]
    drift = regime * 0.00012
    noise = rng.normal(0.0, 0.0016, n)
    close = 50.0 * np.exp(np.cumsum(drift + noise))
    open_px = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 0.0008, n)) * close
    high = np.maximum(open_px, close) + spread
    low = np.minimum(open_px, close) - spread
    volume = rng.integers(20_000, 200_000, n)

    frame = pd.DataFrame(
        {"open": open_px, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(stamps, name="timestamp"),
    )
    return frame.round({"open": 4, "high": 4, "low": 4, "close": 4})


class BenchSmaCross(BaseStrategy):
    """Reference fixture: long on a 6/24-bar SMA cross up, out on cross down
    or at the last bar of the session. Not a trading strategy."""

    name = "bench_sma_cross"

    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        fast = data["close"].rolling(6).mean()
        slow = data["close"].rolling(24).mean()
        above = (fast > slow).fillna(False)
        last_bar = pd.Series(data.index.date, index=data.index)
        last_bar = last_bar != last_bar.shift(-1)

        signals: List[Signal] = []
        in_trade = False
        prev = False
        for ts, now, close, eod in zip(data.index, above, data["close"], last_bar):
            if not in_trade and now and not prev and not eod:
                signals.append(Signal(ts, SignalType.LONG, float(close), ""))
                in_trade = True
            elif in_trade and ((prev and not now) or eod):
                signals.append(Signal(ts, SignalType.EXIT_LONG, float(close), ""))
                in_trade = False
            prev = bool(now)
        return signals


class BenchMeanRevert(BaseStrategy):
    """Reference fixture: long when close sits 2 sigma under its 30-bar mean,
    out on the mean or at the last bar of the session. Not a trading strategy."""

    name = "bench_mean_revert"

    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        mean = data["close"].rolling(30).mean()
        std = data["close"].rolling(30).std()
        z = ((data["close"] - mean) / std).fillna(0.0)
        last_bar = pd.Series(data.index.date, index=data.index)
        last_bar = last_bar != last_bar.shift(-1)

        signals: List[Signal] = []
        in_trade = False
        for ts, zz, close, eod in zip(data.index, z, data["close"], last_bar):
            if not in_trade and zz < -2.0 and not eod:
                signals.append(Signal(ts, SignalType.LONG, float(close), ""))
                in_trade = True
            elif in_trade and (zz >= 0.0 or eod):
                signals.append(Signal(ts, SignalType.EXIT_LONG, float(close), ""))
                in_trade = False
        return signals


def reference_strategies() -> Dict[str, type]:
    return {cls.name: cls for cls in (BenchSmaCross, BenchMeanRevert)}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def data_hash(frames: Dict[str, pd.DataFrame]) -> str:
    """Content hash of the bars a run used: symbol, timestamps and OHLCV.

    Two rows with different hashes were not measured on the same data and must
    not be compared, however alike their suites look.
    """
    digest = hashlib.sha256()
    for symbol in sorted(frames):
        frame = frames[symbol]
        digest.update(symbol.encode())
        if frame is None or frame.empty:
            digest.update(b"<empty>")
            continue
        index = pd.DatetimeIndex(frame.index)
        if index.tz is not None:
            index = index.tz_convert("UTC")
        digest.update(np.asarray(index.asi8, dtype="<i8").tobytes())
        cols = [c for c in ("open", "high", "low", "close", "volume") if c in frame]
        values = np.round(frame[cols].to_numpy(dtype="float64"), 6)
        digest.update(np.ascontiguousarray(values, dtype="<f8").tobytes())
    return digest.hexdigest()[:16]


def _round(value: Optional[float], places: int = 4) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, places)


def score_strategy(
    strategy_cls: type,
    frames: Dict[str, pd.DataFrame],
    suite: Suite,
    params: Optional[StrategyParams] = None,
) -> Dict[str, Any]:
    """Run one strategy over every suite symbol and pool the results.

    Trades are pooled across symbols before any ratio is taken: averaging
    per-symbol expectancies would weight a 3-trade symbol like a 300-trade one.
    The daily curve treats the symbols as one book, each sized as the engine
    sizes it (10% of ``initial_capital`` per position).
    """
    engine = SimpleBacktestEngine(
        initial_capital=suite.initial_capital,
        commission=suite.commission,
        slippage=suite.slippage,
    )
    trade_frames: List[pd.DataFrame] = []
    sessions: set = set()
    signals = rejected = 0
    errors: List[str] = []

    for symbol in suite.symbols:
        bars = frames.get(symbol)
        if bars is None or bars.empty:
            errors.append(f"{symbol}:no_data")
            continue
        strategy = strategy_cls(params) if params is not None else strategy_cls()
        result = engine.run(strategy, bars.copy(), symbol)
        if result.status != "ok":
            errors.append(f"{symbol}:{result.reason}")
            continue
        signals += int(result.signals_count or 0)
        rejected += int(result.signals_rejected or 0)
        sessions.update(ts.date() for ts in bars.index)
        if result.trades is not None and not result.trades.empty:
            trade_frames.append(result.trades.assign(symbol=symbol))

    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    n = int(len(trades))
    row: Dict[str, Any] = {
        "strategy": strategy_cls.name,
        "trades": n,
        "signals": signals,
        "signals_rejected": rejected,
        "symbols_with_errors": errors,
    }

    if n:
        pnl = trades["pnl_pct"].astype(float)
        gross_profit = float(trades.loc[pnl > 0, "pnl_dollar"].sum())
        gross_loss = abs(float(trades.loc[pnl <= 0, "pnl_dollar"].sum()))
        capital = suite.initial_capital * max(len(suite.symbols), 1)
        curve = metrics.daily_equity_curve(
            capital, zip(trades["exit_time"], trades["pnl_dollar"]), sorted(sessions),
        )
        equity = [value for _, value in curve]
        sharpe, reliable = metrics.sharpe_ratio(metrics.simple_returns(equity))
        row.update(
            expectancy_bps=_round(pnl.mean() * 1e4, 3),
            win_rate=_round((pnl > 0).mean()),
            profit_factor=_round(gross_profit / gross_loss) if gross_loss > 0 else None,
            total_return=_round(float(trades["pnl_dollar"].sum()) / capital, 6),
            daily_sharpe=_round(sharpe, 3),
            sharpe_reliable=bool(reliable),
            max_drawdown=_round(metrics.max_drawdown(equity), 6),
        )
    else:
        row.update(
            expectancy_bps=None, win_rate=None, profit_factor=None,
            total_return=0.0, daily_sharpe=None, sharpe_reliable=False,
            max_drawdown=0.0,
        )

    row["valid"] = n >= suite.min_trades
    row["reason"] = None if row["valid"] else (
        "no_data" if not sessions else f"fewer_than_{suite.min_trades}_trades"
    )
    return row


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The suite-level score: trade-weighted expectancy over valid strategies."""
    valid = [r for r in rows if r.get("valid")]
    trades = sum(r["trades"] for r in valid)
    weighted = (
        sum(r["expectancy_bps"] * r["trades"] for r in valid) / trades if trades else None
    )
    return {
        "strategy": "suite_summary",
        "strategies": len(rows),
        "valid_strategies": len(valid),
        "positive_strategies": sum(1 for r in valid if (r["expectancy_bps"] or 0) > 0),
        "trades": trades,
        "expectancy_bps": _round(weighted, 3),
        "valid": bool(valid),
    }


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

def _git_sha() -> Optional[str]:
    sha = os.getenv("FALCON_GIT_SHA")
    if sha:
        return sha[:12]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_frames(suite: Suite, window: str, feed=None) -> Dict[str, pd.DataFrame]:
    """Bars for every suite symbol in one window."""
    start, end = suite.windows[window]
    if suite.source == "synthetic":
        return {s: synthetic_bars(s, start, end, suite.interval) for s in suite.symbols}
    if feed is None:
        from falcon_core.backtesting.data_feed import DataFeed
        feed = DataFeed()
    frames = {}
    for symbol in suite.symbols:
        try:
            frames[symbol] = feed.get_historical_data(
                symbol, start, end, interval=suite.interval, source=suite.source,
            )
        except Exception as exc:  # one bad symbol must not sink the run
            logger.warning("bench: %s %s..%s failed to load: %s", symbol, start, end, exc)
            frames[symbol] = pd.DataFrame()
    return frames


def run_bench(
    suite: Suite,
    strategies: Dict[str, type],
    window: str = "oos",
    tag: str = "run",
    frames: Optional[Dict[str, pd.DataFrame]] = None,
    now: Optional[_dt.datetime] = None,
) -> List[Dict[str, Any]]:
    """Score each strategy on one suite window. Returns strategy rows + summary."""
    if window not in suite.windows:
        raise ValueError(f"suite {suite.label} has no window {window!r}")
    if suite.strategies:
        missing = [s for s in suite.strategies if s not in strategies]
        if missing:
            logger.warning("bench: suite names strategies not loaded: %s", missing)
        strategies = {k: v for k, v in strategies.items() if k in suite.strategies}

    frames = frames if frames is not None else load_frames(suite, window)
    common = {
        "schema": ROW_SCHEMA,
        "ts": (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds"),
        "tag": tag,
        "git_sha": _git_sha(),
        "suite": suite.label,
        "window": window,
        "window_start": suite.windows[window][0],
        "window_end": suite.windows[window][1],
        "interval": suite.interval,
        "data_hash": data_hash(frames),
        "min_trades": suite.min_trades,
        # A label the operator chooses, never the hostname.
        "machine": os.getenv("FALCON_BENCH_MACHINE") or None,
    }

    rows = []
    for name in sorted(strategies):
        try:
            scored = score_strategy(strategies[name], frames, suite)
        except Exception as exc:
            logger.exception("bench: %s raised", name)
            scored = {
                "strategy": name, "trades": 0, "valid": False,
                "reason": f"error:{type(exc).__name__}", "expectancy_bps": None,
            }
        rows.append({**common, **scored})
    rows.append({**common, **summarize(rows)})
    return rows


# --------------------------------------------------------------------------
# Results log and comparison
# --------------------------------------------------------------------------

def write_rows(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def read_rows(path: str) -> List[Dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def latest_run(rows: Sequence[Dict[str, Any]], tag: Optional[str] = None) -> List[Dict[str, Any]]:
    """The rows of the most recent run in a log (optionally of one tag)."""
    pool = [r for r in rows if tag is None or r.get("tag") == tag]
    if not pool:
        return []
    key = max((r["ts"], r.get("suite"), r.get("window")) for r in pool)
    return [r for r in pool if (r["ts"], r.get("suite"), r.get("window")) == key]


@dataclass
class Comparison:
    comparable: bool
    regressions: List[str] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.comparable and not self.regressions


def compare_runs(
    current: Sequence[Dict[str, Any]],
    baseline: Sequence[Dict[str, Any]],
    tolerance_bps: float = 0.0,
    exact: bool = False,
) -> Comparison:
    """Compare a run with a baseline run of the same suite, window and data.

    A regression is: suite expectancy down by more than ``tolerance_bps``, a
    valid strategy whose expectancy fell by more than that, or a valid
    strategy that is no longer valid. With ``exact``, any change in trades or
    expectancy is a regression -- that is the right check for the synthetic
    suite, where the numbers are a function of the code alone.
    """
    def keyed(rows):
        return {r["strategy"]: r for r in rows}

    cur, base = keyed(current), keyed(baseline)
    cur_s, base_s = cur.get("suite_summary"), base.get("suite_summary")
    if not cur_s or not base_s:
        return Comparison(False, regressions=["missing suite_summary row"])
    for field_name in ("suite", "window", "data_hash"):
        if cur_s.get(field_name) != base_s.get(field_name):
            return Comparison(
                False,
                regressions=[f"not comparable: {field_name} {base_s.get(field_name)} -> {cur_s.get(field_name)}"],
            )

    out = Comparison(True)
    for name in sorted(set(cur) | set(base)):
        c, b = cur.get(name), base.get(name)
        if c is None:
            (out.regressions if b.get("valid") else out.changes).append(f"{name}: missing from run")
            continue
        if b is None:
            out.changes.append(f"{name}: new (expectancy {c.get('expectancy_bps')} bps, {c.get('trades')} trades)")
            continue
        ce, be = c.get("expectancy_bps"), b.get("expectancy_bps")
        line = f"{name}: {be} -> {ce} bps, trades {b.get('trades')} -> {c.get('trades')}"
        if exact:
            if c.get("trades") != b.get("trades") or (ce is None) != (be is None) or (
                ce is not None and abs(ce - be) > 1e-6
            ):
                out.regressions.append(line)
            continue
        if b.get("valid") and not c.get("valid"):
            out.regressions.append(line + " (no longer valid)")
        elif b.get("valid") and ce is not None and be is not None and ce < be - tolerance_bps:
            out.regressions.append(line)
        elif ce is not None and be is not None and ce > be + tolerance_bps:
            out.improvements.append(line)
        elif c.get("trades") != b.get("trades"):
            out.changes.append(line)
    return out
