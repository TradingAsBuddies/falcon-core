"""--dry-run must not persist (falcon-core#19).

feedback_loop_cli advertises `--dry-run  # report, write nothing` but only
logged a line and then called run_feedback_loop unconditionally, which has
no dry_run parameter and writes to the results DB, the results JSON file,
and the webhook on every run.

These tests drive run_feedback_loop with the data feed / engine / optimizer
stubbed out, and a recording fake results store, so they need neither pandas
nor network access.
"""

import json
import sys
import types
from datetime import date
from pathlib import Path

import pytest

# scheduler.py lives under src/; conftest-free path setup mirroring other tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from falcon_core.backtesting.scheduler import FeedbackLoopScheduler  # noqa: E402


class _FakeStore:
    def __init__(self):
        self.backtest_runs = []
        self.feedback_results = []

    def store_backtest_run(self, record):
        self.backtest_runs.append(record)

    def store_feedback_result(self, record):
        self.feedback_results.append(record)


class _FakeParams:
    pass


class _FakeStrategy:
    def __init__(self, params=None):
        self.params = params

    @classmethod
    def default_params(cls):
        return _FakeParams()


class _FakeData:
    empty = False


class _FakeResult:
    total_return = 0.01
    max_drawdown = -0.02
    total_trades = 3
    win_rate = 0.5
    sharpe_ratio = 1.2
    signals = [object(), object()]


def _install_stubs(monkeypatch):
    data_feed = types.ModuleType("falcon_core.backtesting.data_feed")

    class FakeDataFeed:
        def get_historical_data(self, **kwargs):
            return _FakeData()

    data_feed.DataFeed = FakeDataFeed

    engine = types.ModuleType("falcon_core.backtesting.engine")

    class FakeEngine:
        def __init__(self, initial_capital=None):
            pass

        def run(self, strategy, data, symbol=None):
            return _FakeResult()

    engine.SimpleBacktestEngine = FakeEngine

    optimizer = types.ModuleType("falcon_core.backtesting.optimizer")

    class FakeFeedbackLoop:
        def __init__(self, strategy_cls):
            pass

        def analyze_results(self, backtest_results):
            return {"apply_recommended": False, "new_params": {}, "avg_sharpe": 1.2}

    optimizer.FeedbackLoop = FakeFeedbackLoop

    strategies = types.ModuleType("falcon_core.backtesting.strategies")
    strategies.get_available_strategies = lambda: {"fake_strategy": _FakeStrategy}

    monkeypatch.setitem(sys.modules, "falcon_core.backtesting.data_feed", data_feed)
    monkeypatch.setitem(sys.modules, "falcon_core.backtesting.engine", engine)
    monkeypatch.setitem(sys.modules, "falcon_core.backtesting.optimizer", optimizer)
    monkeypatch.setitem(sys.modules, "falcon_core.backtesting.strategies", strategies)


def _make_scheduler(tmp_path):
    config = tmp_path / "strategies.json"
    config.write_text(json.dumps({
        "strategies": {
            "fake_strategy": {
                "enabled": True,
                "symbols": ["SPY"],
                "interval": "5m",
                "params": {},
            }
        }
    }))
    sched = FeedbackLoopScheduler(
        config_path=str(config),
        results_dir=str(tmp_path / "results"),
        db_path=str(tmp_path / "results.db"),
    )
    sched._results_store = _FakeStore()
    return sched


SESSION = date(2026, 9, 8)  # a Tuesday session


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    _install_stubs(monkeypatch)
    sched = _make_scheduler(tmp_path)
    notified = []
    monkeypatch.setattr(sched, "_send_notification", lambda r: notified.append(r))

    results = sched.run_feedback_loop(SESSION, dry_run=True)

    assert results["strategies"]["fake_strategy"]["aggregate"]["total_trades"] == 3
    assert sched._results_store.backtest_runs == []
    assert sched._results_store.feedback_results == []
    assert list((tmp_path / "results").glob("feedback_*.json")) == []
    assert notified == []


def test_real_run_still_persists(tmp_path, monkeypatch):
    _install_stubs(monkeypatch)
    sched = _make_scheduler(tmp_path)

    sched.run_feedback_loop(SESSION)

    assert len(sched._results_store.backtest_runs) == 1
    assert len(sched._results_store.feedback_results) == 1
    assert list((tmp_path / "results").glob("feedback_*.json"))


def test_cli_threads_dry_run_to_scheduler(monkeypatch):
    import falcon_core.feedback_loop_cli as cli

    captured = {}

    class FakeScheduler:
        def run_feedback_loop(self, trading_date, dry_run=False):
            captured["dry_run"] = dry_run
            return {}

    fake_mod = types.ModuleType("falcon_core.backtesting.scheduler")
    fake_mod.FeedbackLoopScheduler = FakeScheduler
    monkeypatch.setitem(sys.modules, "falcon_core.backtesting.scheduler", fake_mod)

    assert cli.main(["--date", "2026-09-08", "--dry-run"]) == cli.EXIT_OK
    assert captured["dry_run"] is True
