"""Tests for falcon-bench (falcon_core.bench).

The synthetic suite is a pure function of the code: same engine, same
metrics, same seeded bars, same numbers. The baseline test below therefore
fails whenever a change moves the engine's or the metrics' results, which is
the point -- either the change was a bug, or it was intended and the baseline
is regenerated in the same PR:

    FALCON_GIT_SHA=$(git rev-parse --short=12 HEAD) \\
        falcon-bench --synthetic --tag baseline --out bench/synthetic-baseline.jsonl
    (delete the old rows first)
"""

import json
import os

import pandas as pd
import pytest

from falcon_core import bench, bench_cli

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(HERE, "..", "bench", "synthetic-baseline.jsonl")


@pytest.fixture(scope="module")
def synthetic_rows():
    return bench.run_bench(bench.SYNTHETIC_SUITE, bench.reference_strategies(), tag="test")


def by_name(rows):
    return {r["strategy"]: r for r in rows}


def test_synthetic_bars_are_deterministic_rth_bars():
    a = bench.synthetic_bars("SYNA", "2026-01-05", "2026-01-09")
    b = bench.synthetic_bars("SYNA", "2026-01-05", "2026-01-09")
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 5 * 78
    assert str(a.index.tz) == "America/New_York"
    assert a.index[0].strftime("%H:%M") == "09:30"
    assert a.index[77].strftime("%H:%M") == "15:55"
    assert (a["high"] >= a[["open", "close"]].max(axis=1)).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1)).all()


def test_data_hash_tracks_content():
    frames = {"SYNA": bench.synthetic_bars("SYNA", "2026-01-05", "2026-01-09")}
    h = bench.data_hash(frames)
    assert h == bench.data_hash({k: v.copy() for k, v in frames.items()})
    changed = {"SYNA": frames["SYNA"].copy()}
    changed["SYNA"].iloc[10, changed["SYNA"].columns.get_loc("close")] += 0.01
    assert bench.data_hash(changed) != h


def test_run_has_one_row_per_strategy_and_a_summary(synthetic_rows):
    names = [r["strategy"] for r in synthetic_rows]
    assert names == ["bench_mean_revert", "bench_sma_cross", "suite_summary"]
    hashes = {r["data_hash"] for r in synthetic_rows}
    assert len(hashes) == 1


def test_rows_carry_no_hostname(synthetic_rows, monkeypatch):
    import socket
    host = socket.gethostname()
    for row in synthetic_rows:
        assert row["machine"] in (None, os.getenv("FALCON_BENCH_MACHINE"))
        if host:
            assert host not in json.dumps(row)


def test_expectancy_is_net_mean_trade_return_in_bps(synthetic_rows):
    suite = bench.SYNTHETIC_SUITE
    frames = bench.load_frames(suite, "oos")
    engine = bench.SimpleBacktestEngine(
        initial_capital=suite.initial_capital,
        commission=suite.commission, slippage=suite.slippage,
    )
    pnl = []
    for symbol in suite.symbols:
        result = engine.run(bench.BenchSmaCross(), frames[symbol].copy(), symbol)
        pnl.extend(result.trades["pnl_pct"].tolist())
    row = by_name(synthetic_rows)["bench_sma_cross"]
    assert row["trades"] == len(pnl)
    assert row["expectancy_bps"] == pytest.approx(sum(pnl) / len(pnl) * 1e4, abs=1e-3)


def test_min_trades_floor_marks_rows_invalid():
    suite = bench.Suite.from_dict({
        "name": "tiny", "version": 1, "symbols": ["SYNA"], "interval": "5m",
        "windows": {"oos": {"start": "2026-01-05", "end": "2026-01-06"}},
        "source": "synthetic", "min_trades": 10_000,
    })
    rows = bench.run_bench(suite, bench.reference_strategies())
    for row in rows[:-1]:
        assert row["valid"] is False
        assert row["reason"] == "fewer_than_10000_trades"
    summary = rows[-1]
    assert summary["valid"] is False
    assert summary["expectancy_bps"] is None


def test_missing_data_is_not_a_zero_score():
    suite = bench.SYNTHETIC_SUITE
    rows = bench.run_bench(
        suite, bench.reference_strategies(),
        frames={s: pd.DataFrame() for s in suite.symbols},
    )
    for row in rows[:-1]:
        assert row["trades"] == 0
        assert row["valid"] is False
        assert row["reason"] == "no_data"
        assert row["expectancy_bps"] is None


def test_compare_flags_drops_and_invalidations(synthetic_rows):
    worse = [dict(r) for r in synthetic_rows]
    for r in worse:
        if r["strategy"] == "bench_sma_cross":
            r["expectancy_bps"] -= 5.0
    out = bench.compare_runs(worse, synthetic_rows, tolerance_bps=2.0)
    assert out.comparable and not out.ok
    assert any("bench_sma_cross" in line for line in out.regressions)

    within = bench.compare_runs(worse, synthetic_rows, tolerance_bps=10.0)
    assert within.ok

    gone = [dict(r) for r in synthetic_rows]
    for r in gone:
        if r["strategy"] == "bench_mean_revert":
            r["valid"] = False
    assert not bench.compare_runs(gone, synthetic_rows, tolerance_bps=100.0).ok


def test_compare_refuses_different_data(synthetic_rows):
    other = [dict(r, data_hash="0" * 16) for r in synthetic_rows]
    out = bench.compare_runs(other, synthetic_rows)
    assert not out.comparable
    assert "data_hash" in out.regressions[0]


def test_matches_committed_synthetic_baseline(synthetic_rows):
    """A change that moves engine or metric results must update the baseline."""
    baseline = bench.latest_run(bench.read_rows(BASELINE), tag="baseline")
    assert baseline, "bench/synthetic-baseline.jsonl has no baseline run"
    out = bench.compare_runs(synthetic_rows, baseline, exact=True)
    assert out.ok, out.regressions


def test_cli_writes_rows_and_compares(tmp_path, capsys):
    log = tmp_path / "bench.jsonl"
    assert bench_cli.main(["--synthetic", "--out", str(log), "--tag", "baseline"]) == 0
    assert bench_cli.main([
        "--synthetic", "--out", str(log),
        "--compare", str(log), "--compare-tag", "baseline", "--exact",
    ]) == bench_cli.EXIT_OK
    rows = bench.read_rows(str(log))
    assert len(rows) == 6
    assert {r["tag"] for r in rows} == {"baseline", "run"}
    assert "no regressions" in capsys.readouterr().out


def test_cli_exits_regression_against_a_better_baseline(tmp_path):
    log = tmp_path / "base.jsonl"
    rows = bench.run_bench(bench.SYNTHETIC_SUITE, bench.reference_strategies(), tag="baseline")
    for r in rows:
        if r.get("expectancy_bps") is not None:
            r["expectancy_bps"] += 50.0
    bench.write_rows(str(log), rows)
    code = bench_cli.main(["--synthetic", "--compare", str(log), "--tolerance-bps", "1"])
    assert code == bench_cli.EXIT_REGRESSION
