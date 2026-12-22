"""CLI for falcon-bench: score strategies on a frozen suite and log the result.

    falcon-bench --synthetic                          # CI: no keys, deterministic
    falcon-bench --synthetic --compare bench/synthetic-baseline.jsonl --exact
    falcon-bench --suite suite.json --out bench.jsonl --tag baseline
    falcon-bench --suite suite.json --out bench.jsonl \\
        --compare bench.jsonl --compare-tag baseline --tolerance-bps 2

Exit codes: 0 ok, 1 the run failed, 3 regression against the comparison run,
4 the comparison run is not comparable (different suite, window or data).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Dict, List, Optional

from falcon_core import bench

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REGRESSION = 3
EXIT_NOT_COMPARABLE = 4


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="falcon-bench",
        description="Score strategies on a frozen benchmark suite.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--suite", help="Suite definition (JSON).")
    src.add_argument(
        "--synthetic", action="store_true",
        help="Built-in synthetic suite and reference strategies (no keys, no network).",
    )
    p.add_argument("--window", default="oos", help="Suite window to score (default: oos).")
    p.add_argument("--strategy-dir", help="Load strategies from this directory "
                   "(default: FALCON_STRATEGY_DIR).")
    p.add_argument("--from-db", action="store_true",
                   help="Also load strategies from strategy_roster (DB wins on name).")
    p.add_argument("--out", help="Append result rows to this JSONL file.")
    p.add_argument("--tag", default="run", help="Tag for these rows, e.g. baseline (default: run).")
    p.add_argument("--compare", help="JSONL log holding the run to compare against.")
    p.add_argument("--compare-tag", help="Compare against the latest run with this tag.")
    p.add_argument("--tolerance-bps", type=float, default=0.0,
                   help="Allowed expectancy drop before it counts as a regression.")
    p.add_argument("--exact", action="store_true",
                   help="Any change in trades or expectancy is a regression.")
    p.add_argument("--json", action="store_true", dest="as_json",
                   help="Print the rows as JSON instead of a table.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def _load_strategies(args) -> Dict[str, type]:
    import os
    from falcon_core.backtesting import strategy_loader

    if args.strategy_dir:
        os.environ["FALCON_STRATEGY_DIR"] = args.strategy_dir
    db = None
    if args.from_db:
        from falcon_core import get_db_manager
        db = get_db_manager()
    return strategy_loader.get_all_strategies(db)


def _fmt(value, width: int, places: int = 1) -> str:
    if value is None:
        return "-".rjust(width)
    if isinstance(value, float):
        return f"{value:.{places}f}".rjust(width)
    return str(value).rjust(width)


def _print_table(rows: List[dict]) -> None:
    head = rows[-1]
    print(f"{head['suite']}  window={head['window']} "
          f"({head['window_start']}..{head['window_end']})  data={head['data_hash']}  "
          f"git={head.get('git_sha') or '-'}")
    print(f"{'strategy':28} {'trades':>7} {'exp_bps':>8} {'win%':>6} {'sharpe':>7} {'valid':>6}")
    for r in rows:
        win = r.get("win_rate")
        print(
            f"{r['strategy'][:28]:28} {_fmt(r.get('trades'), 7)} "
            f"{_fmt(r.get('expectancy_bps'), 8, 2)} "
            f"{_fmt(None if win is None else win * 100, 6)} "
            f"{_fmt(r.get('daily_sharpe'), 7, 2)} {_fmt('yes' if r.get('valid') else 'no', 6)}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.synthetic:
            suite = bench.SYNTHETIC_SUITE
            strategies = bench.reference_strategies()
        else:
            suite = bench.Suite.load(args.suite)
            strategies = _load_strategies(args)
        if not strategies:
            print("falcon-bench: no strategies loaded", file=sys.stderr)
            return EXIT_FAILED
        rows = bench.run_bench(suite, strategies, window=args.window, tag=args.tag)
    except Exception as exc:
        logging.getLogger(__name__).exception("falcon-bench failed")
        print(f"falcon-bench: {exc}", file=sys.stderr)
        return EXIT_FAILED

    # Read the comparison run before appending, so --out and --compare may be
    # the same file.
    baseline = None
    if args.compare:
        baseline = bench.latest_run(bench.read_rows(args.compare), tag=args.compare_tag)
        if not baseline:
            print(f"falcon-bench: no comparable run in {args.compare}", file=sys.stderr)
            return EXIT_NOT_COMPARABLE

    if args.out:
        bench.write_rows(args.out, rows)

    if args.as_json:
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        _print_table(rows)

    if baseline is None:
        return EXIT_OK

    result = bench.compare_runs(rows, baseline, args.tolerance_bps, args.exact)
    for line in result.regressions:
        print(f"REGRESSION  {line}")
    for line in result.improvements:
        print(f"improved    {line}")
    for line in result.changes:
        print(f"changed     {line}")
    if not result.comparable:
        return EXIT_NOT_COMPARABLE
    if result.regressions:
        return EXIT_REGRESSION
    print("no regressions against the comparison run")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
