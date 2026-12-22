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

## Command-line tools

All commands below are installed by `pip install falcon-core`. Run any of them
with `--help` for the full option list.

| Command | Purpose | Usage |
| ------- | ------- | ----- |
| `falcon-backtest` | Run or optimise a backtest | `falcon-backtest run <strategy> <symbol>` · `falcon-backtest optimize <strategy> <symbol>` · `falcon-backtest list-strategies` · `falcon-backtest feedback <strategy>` |
| `falcon-data-sync` | Sync Polygon flat files into PostgreSQL | `falcon-data-sync daily` · `falcon-data-sync minute` · `falcon-data-sync backfill --from YYYY-MM-DD` · `falcon-data-sync status` |
| `falcon-strategy-seed` | Seed the strategy roster and manage rotation | `falcon-strategy-seed` · `falcon-strategy-seed --status` · `falcon-strategy-seed --promote <name>` · `falcon-strategy-seed --demote <name> --reason "..."` |
| `falcon-migrate-strategies` | Move hardcoded `.py` strategies into `strategy_roster.strategy_code` | `falcon-migrate-strategies` (dry run) · `--apply` · `--verify` |
| `falcon-advisor` | AI strategy analysis, proposals and budgets | `falcon-advisor run` · `falcon-advisor budget` · `falcon-advisor proposals` · `falcon-advisor reset-monthly` |
| `falcon-feedback-loop` | Run the feedback loop for one trading session | `falcon-feedback-loop` (previous session) · `falcon-feedback-loop --date YYYY-MM-DD` · `--dry-run` · `--json` |
| `falcon-proposal-review` | Review and apply pending advisor proposals | `falcon-proposal-review` · `falcon-proposal-review --dry-run` · `--json` · `--report` |
| `falcon-sentinel` | Run health checks | `falcon-sentinel` (all checks) · `falcon-sentinel --list` · `falcon-sentinel --name data-feed` · `--json` |

`falcon-feedback-loop` is the unit driven by `systemd/falcon-feedback-loop.service`.
In the Quadlet deployment `falcon-proposal-review` runs on a scheduled timer, so
its `--json`/`--report` output is usually read from the timer logs rather than
from a terminal.

## Sentinels

`falcon-sentinel` runs the checks below. Each check is its own sentinel class;
several can live in one module, and `data-feed-minute` and `polygon-minute` are
distinct checks defined in `check_data_feed.py` alongside `data-feed`, not
sub-steps of it. The list matches `sentinel/base.py:_load_builtins`.

| Sentinel | Module | Checks |
| -------- | ------ | ------ |
| `database` | `check_database.py` | Database connectivity and schema |
| `data-feed` | `check_data_feed.py` | Massive flat files return valid daily OHLCV |
| `data-feed-minute` | `check_data_feed.py` | Massive flat files return valid minute bars |
| `polygon-minute` | `check_data_feed.py` | Polygon minute bars are available |
| `data-freshness` | `check_freshness.py` | Latest stored data is current |
| `pipeline-freshness` | `check_freshness.py` | Pipelines have run for recent sessions |
| `strategy-roster` | `check_strategy_roster.py` | Roster is populated and consistent |
| `backtest-engine` | `check_backtest_engine.py` | Backtest results are being recorded |
| `timezone` | `check_timezone.py` | Timestamps are stored in the expected timezone |
| `market-page` | `check_market_page.py` | Market page data source responds |
| `screener-output` | `check_trading_activity.py` | The screener is producing recommendations |
| `trading-activity` | `check_trading_activity.py` | Orders are being placed when signals fire |

## License

MIT
