# Falcon Core

Shared libraries for the Falcon Trading Platform.

## Installation

```bash
pip install git+https://github.com/TradingAsBuddies/falcon-core.git
```

For PostgreSQL support:
```bash
pip install git+https://github.com/TradingAsBuddies/falcon-core.git#egg=falcon-core[postgresql]
```

## Components

### DatabaseManager
Database abstraction supporting SQLite and PostgreSQL.

```python
from falcon_core import get_db_manager

db = get_db_manager()
db.init_schema()
```

### FinvizClient
Rate-limited Finviz Elite API client with exponential backoff.

```python
from falcon_core import get_finviz_client

client = get_finviz_client()
stocks = client.get_stocks(filters="sh_avgvol_o750,sh_price_u20", limit=30)
```

### falcon-bench
Scores every strategy on a **frozen suite** (fixed symbols, interval and date
windows) so runs are comparable and "better" is a number: net expectancy per
trade in bps, after the engine's commission and slippage, with a 30-trade
floor. Each run appends JSON Lines (one row per strategy plus a
`suite_summary` row) carrying the git SHA and a hash of the bars used; runs are
only compared when suite, window and data hash match.

```bash
# CI / any machine: synthetic bars + reference fixtures, no keys, deterministic
falcon-bench --synthetic --compare bench/synthetic-baseline.jsonl --exact

# Trading machine: real suite (see bench/suite.example.json), record a baseline once
falcon-bench --suite suite.json --out bench.jsonl --tag baseline

# Every later run: append and fail (exit 3) on a drop of more than 2 bps
falcon-bench --suite suite.json --out bench.jsonl \
    --compare bench.jsonl --compare-tag baseline --tolerance-bps 2
```

Set `FALCON_BENCH_MACHINE` to a label (for example `primary`) to tag rows; the
hostname is never recorded. Exit codes: 0 ok, 1 failed, 3 regression,
4 not comparable.

The `bench` GitHub Actions workflow (`.github/workflows/bench.yml`) runs the
unit tests and the synthetic bench against the committed baseline on every
pull request and on pushes to `main`, on Python 3.11 and 3.12. An intended
change to the engine or metrics regenerates `bench/synthetic-baseline.jsonl`
in the same PR.

### Configuration
Environment variables:
- `DB_TYPE` - `sqlite` or `postgresql`
- `DB_PATH` - Path to SQLite database (used when `DB_TYPE=sqlite`)
- `DATABASE_URL` - Full PostgreSQL connection string (e.g. `postgresql://user:pass@host:5432/dbname`); takes precedence over the individual `DB_*` variables below
- `DB_HOST` - PostgreSQL host (used when `DB_TYPE=postgresql` and `DATABASE_URL` is not set)
- `DB_PORT` - PostgreSQL port (default: `5432`)
- `DB_NAME` - PostgreSQL database name
- `DB_USER` - PostgreSQL username
- `DB_PASSWORD` - PostgreSQL password
- `FINVIZ_AUTH_KEY` - Finviz Elite authentication key

## License

MIT
