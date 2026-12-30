"""Automated promotion and retirement gates (falcon-strategy-seed --rotate).

A fake database stands in for PostgreSQL; nothing here needs a connection.
"""
import os
import sys
from datetime import datetime, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from falcon_core import strategy_seeder as seeder  # noqa: E402


def _row(name, status="backtest", sharpe=1.0, win_rate=0.5, last_bt=None, **extra):
    row = {
        "strategy_name": name, "status": status,
        "backtest_sharpe": sharpe, "backtest_win_rate": win_rate,
        "backtest_total_return": 0.1, "backtest_profit_factor": 1.5,
        "paper_sharpe": None, "paper_win_rate": None, "paper_profit_factor": None,
        "last_backtest_at": last_bt or datetime.now() - timedelta(days=1),
        "promoted_at": None, "demoted_at": None,
    }
    row.update(extra)
    return row


class FakeDB:
    def __init__(self, roster, recent_trades=10, cycles=None):
        self.roster, self.recent_trades, self.cycles = roster, recent_trades, cycles or []
        self.writes = []

    def execute(self, query, params=None, fetch=None):
        q = " ".join(query.split())
        if q.startswith(("UPDATE", "INSERT")):
            self.writes.append((q, params))
            return 1
        if "FROM strategy_roster" in q:
            return self.roster
        if "zero_cycles" in q:
            return self.cycles
        if "COALESCE(sum(total_trades)" in q:
            return {"trades": self.recent_trades}
        return None

    def wrote(self, prefix):
        return [w for w in self.writes if w[0].startswith(prefix)]


def test_a_strategy_passing_every_gate_is_promoted_to_paper_trading():
    db = FakeDB([_row("alpha")])
    actions = seeder.auto_rotate(db)
    assert [a["name"] for a in actions["promoted"]] == ["alpha"]
    update, = db.wrote("UPDATE strategy_roster")
    assert update[1][0] == "paper_trading" and update[1][-1] == "alpha"
    log, = db.wrote("INSERT INTO strategy_rotation_log")
    assert log[1][:3] == ("alpha", "backtest", "paper_trading")


@pytest.mark.parametrize("change", [
    {"sharpe": 0.0},                      # not strictly positive
    {"win_rate": 0.10},                   # below 20%
    {"last_bt": datetime.now() - timedelta(days=30)},   # stale backtest
])
def test_a_strategy_failing_any_gate_stays_in_backtest(change):
    db = FakeDB([_row("alpha", **change)])
    actions = seeder.auto_rotate(db)
    assert actions["promoted"] == [] and db.writes == []


def test_too_few_recent_trades_blocks_promotion():
    db = FakeDB([_row("alpha")], recent_trades=2)
    assert seeder.auto_rotate(db)["promoted"] == [] and db.writes == []


def test_an_implausible_sharpe_is_held_not_promoted():
    """A Sharpe above the ceiling is a metric fault, not a finding."""
    db = FakeDB([_row("alpha", sharpe=25.98)])
    actions = seeder.auto_rotate(db)
    assert actions["promoted"] == [] and db.writes == []
    assert actions["unchanged"][0]["note"].startswith("HELD")


def test_a_strategy_that_never_trades_is_retired():
    cycles = [{"strategy_name": "alpha", "zero_cycles": 3, "total_cycles": 3}]
    db = FakeDB([_row("alpha", sharpe=0.0)], cycles=cycles)
    actions = seeder.auto_rotate(db)
    assert [a["name"] for a in actions["retired"]] == ["alpha"]
    assert db.wrote("UPDATE strategy_roster")[0][1][0] == "retired"


def test_a_strategy_stuck_in_review_is_retired_after_the_limit():
    old = datetime.now() - timedelta(days=45)
    db = FakeDB([_row("alpha", status="review", demoted_at=old)])
    assert [a["name"] for a in seeder.auto_rotate(db)["retired"]] == ["alpha"]


def test_paper_trading_is_never_moved_to_live_automatically():
    row = _row("alpha", status="paper_trading", paper_sharpe=3.0, paper_win_rate=0.9,
               paper_total_trades=10)
    db = FakeDB([row])
    actions = seeder.auto_rotate(db)
    assert db.wrote("UPDATE strategy_roster") == []
    assert actions["promoted"][0]["to"] == "live"       # reported as ready only


def test_a_dry_run_writes_nothing_at_all():
    """Including the rotation report: the original wrote it even on a dry run."""
    cycles = [{"strategy_name": "dead", "zero_cycles": 4, "total_cycles": 4}]
    db = FakeDB([_row("alpha"), _row("dead", sharpe=0.0)], cycles=cycles)
    actions = seeder.auto_rotate(db, dry_run=True)
    assert actions["promoted"] and actions["retired"]
    assert db.writes == []


def test_a_real_run_records_a_rotation_report():
    db = FakeDB([_row("alpha")])
    seeder.auto_rotate(db)
    assert len(db.wrote("INSERT INTO agent_memory")) == 1


def test_retired_strategies_are_left_alone():
    db = FakeDB([_row("alpha", status="retired")])
    assert seeder.auto_rotate(db)["unchanged"][0]["status"] == "retired" and db.writes == []


def test_an_empty_roster_is_not_an_error():
    assert seeder.auto_rotate(FakeDB([]))["promoted"] == []
