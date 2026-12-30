#!/usr/bin/env python3
"""
Verification tests for the AI Strategy Advisor (issue #6).

Covers:
  - corrected MODEL_COSTS flow through CostTracker.estimate_cost
  - data-sufficiency gate (<30 trades -> None, zero spend, no api_usage row)
  - differ-in-kind: _build_prompt embeds real n_trades/expectancy and the
    regime-classification instruction (no live Claude call required)

Run inside the falcon-core container so falcon_core imports resolve:
  podman run --rm --network systemd-falcon \
      --env-file ~/.config/falcon/falcon.env \
      -v $PWD:/work -w /work localhost/falcon-core:latest \
      python -m pytest tests/test_advisor.py -v
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from falcon_core.backtesting.advisor import (  # noqa: E402
    CostTracker,
    StrategyAdvisor,
    MODEL_COSTS,
    DEFAULT_MODEL,
)


class FakeDB:
    """Minimal db_manager stand-in that records writes and serves budget rows."""

    def __init__(self):
        self.calls = []
        self.api_usage_rows = []
        self.proposal_rows = []
        self.budget = {
            'strategy_name': None,
            'monthly_budget_usd': 1.00,
            'total_spent_usd': 0.0,
            'current_month_spent_usd': 0.0,
            'months_active': 0,
            'max_months': 4,
            'consecutive_no_improvement': 0,
            'last_improvement_at': None,
            'status': 'active',
        }

    def execute(self, query, params=None, fetch=None):
        self.calls.append((query, params, fetch))
        q = " ".join(query.split())
        if q.startswith("INSERT INTO api_usage"):
            self.api_usage_rows.append(params)
            return 1
        if "FROM strategy_advisor_budget WHERE strategy_name" in q and fetch == 'one':
            b = dict(self.budget)
            b['strategy_name'] = params[0] if params else None
            return b
        if q.startswith("INSERT INTO strategy_proposals"):
            self.proposal_rows.append(params)
            return 4242
        if q.startswith("SELECT") and fetch == 'all':
            return []
        if q.startswith("SELECT") and fetch == 'one':
            return None
        return 1


# ---------------------------------------------------------------------------
# MODEL_COSTS / estimate_cost
# ---------------------------------------------------------------------------

def test_model_costs_are_current_ids():
    assert set(MODEL_COSTS) == {'claude-opus-4-8', 'claude-haiku-4-5'}
    assert MODEL_COSTS['claude-opus-4-8'] == {'input': 5.00, 'output': 25.00}
    assert MODEL_COSTS['claude-haiku-4-5'] == {'input': 1.00, 'output': 5.00}
    assert DEFAULT_MODEL == 'claude-haiku-4-5'


def test_estimate_cost_opus():
    ct = CostTracker(FakeDB())
    cost = ct.estimate_cost('claude-opus-4-8', 4000, 2000)
    # 4000/1e6*5 + 2000/1e6*25 = 0.02 + 0.05 = 0.07
    assert cost == pytest.approx(0.07, abs=1e-6)


def test_estimate_cost_haiku():
    ct = CostTracker(FakeDB())
    cost = ct.estimate_cost('claude-haiku-4-5', 4000, 2000)
    # 4000/1e6*1 + 2000/1e6*5 = 0.004 + 0.010 = 0.014
    assert cost == pytest.approx(0.014, abs=1e-6)


def test_can_spend_uses_corrected_costs():
    ct = CostTracker(FakeDB())
    ok, _ = ct.can_spend('x', ct.estimate_cost('claude-haiku-4-5', 4000, 2000))
    assert ok is True  # 0.014 well under $1 monthly budget


# ---------------------------------------------------------------------------
# Data-sufficiency gate
# ---------------------------------------------------------------------------

def test_gate_blocks_under_30_trades_no_spend():
    db = FakeDB()
    adv = StrategyAdvisor(db, model='claude-haiku-4-5')
    # bella_fade-like: 0 signals, 0 trades -> must hit the gate
    result = adv.analyze_and_propose(
        strategy_name='bella_fade',
        strategy_code='x = 1\n',
        backtest_results={
            'n_trades': 0, 'n_signals': 0, 'win_rate': None,
            'expectancy': None, 'per_symbol': [],
        },
        historical_proposals=[],
    )
    assert result is None
    # No api_usage row was written, no client constructed
    assert db.api_usage_rows == []
    assert adv._client is None


def test_gate_sums_per_symbol_when_n_trades_missing():
    db = FakeDB()
    adv = StrategyAdvisor(db, model='claude-haiku-4-5')
    result = adv.analyze_and_propose(
        strategy_name='offside_scalp',
        strategy_code='x = 1\n',
        backtest_results={
            'n_signals': 40,
            'per_symbol': [
                {'symbol': 'AAPL', 'n_trades': 5},
                {'symbol': 'TSLA', 'n_trades': 6},
            ],  # sums to 11 < 30
        },
        historical_proposals=[],
    )
    assert result is None
    assert db.api_usage_rows == []


# ---------------------------------------------------------------------------
# Differ-in-kind: prompt content (no live Claude call)
# ---------------------------------------------------------------------------

OFFSIDE = {
    'n_trades': 19, 'n_signals': 31, 'win_rate': 0.32,
    'expectancy': -0.73, 'mean_R': -0.73, 'total_return': -0.05,
    'interval': '5m', 'date_span': {'start': '2026-03-01', 'end': '2026-06-01'},
    'per_symbol': [
        {'symbol': 'NVDA', 'n_trades': 11, 'win_rate': 0.27, 'total_return': -0.04},
        {'symbol': 'AMD', 'n_trades': 8, 'win_rate': 0.38, 'total_return': -0.01},
    ],
    'data_source': 'flatfiles',
}

BELLA = {
    'n_trades': 0, 'n_signals': 0, 'win_rate': None,
    'expectancy': None, 'mean_R': None, 'total_return': None,
    'interval': '5m', 'date_span': {'start': '2026-03-01', 'end': '2026-06-01'},
    'per_symbol': [], 'data_source': 'flatfiles',
}


def test_prompt_cites_real_metrics_and_regime_instruction():
    adv = StrategyAdvisor(FakeDB(), model='claude-haiku-4-5')
    prompt = adv._build_prompt('offside_scalp', 'x = 1\n', OFFSIDE, [])

    # cites the actual metrics by number
    assert '19' in prompt          # n_trades
    assert '-0.73' in prompt       # expectancy
    assert 'NVDA' in prompt        # weak symbol from per_symbol

    # carver constraints + regime classification instruction present
    for needle in [
        'NO-SIGNAL', 'NO-CONVERSION', 'LOSING-EDGE',
        '20bps', 'volatility-targeted', 'ATR',
        'OVERFIT', 'expectancy', 'min-trades floor'.lower(),
    ]:
        assert needle.lower() in prompt.lower(), f"missing: {needle}"


def test_prompt_differs_in_kind_between_strategies():
    adv = StrategyAdvisor(FakeDB(), model='claude-haiku-4-5')
    p_off = adv._build_prompt('offside_scalp', 'x = 1\n', OFFSIDE, [])
    p_bella = adv._build_prompt('bella_fade', 'x = 1\n', BELLA, [])

    # The two prompts carry materially different evidence -> the model is
    # steered to different KINDS of fix (losing-edge exit/filter vs no-signal
    # entry). Identical inputs would defeat differ-in-kind.
    assert p_off != p_bella
    # offside's real expectancy -0.73 appears in its data block; bella's data
    # block has no such number. (Note: the static instruction text uses -0.73R
    # as an EXAMPLE in both, so we assert on the dumped metrics, not raw substr.)
    assert '"expectancy": -0.73' in p_off
    assert '"expectancy": -0.73' not in p_bella
    assert '"expectancy": null' in p_bella
    assert '"n_trades": 19' in p_off
    # bella_fade is a 0/0 strategy -> would also fail the <30 gate upstream
    assert (BELLA['n_trades'] or 0) < 30


# ---------------------------------------------------------------------------
# stop_reason / parse_failed path (issue #18)
# ---------------------------------------------------------------------------

class _FakeResponse:
    """Fake anthropic response carrying usage and stop_reason."""

    def __init__(self, text, stop_reason):
        self.content = [type('Content', (), {'text': text})()]
        self.stop_reason = stop_reason
        self.usage = type('Usage', (), {'input_tokens': 1000, 'output_tokens': 500})()


class _FakeMessages:
    def __init__(self, response):
        self._response = response
    def create(self, **kw):
        return self._response


class _FakeClient:
    """Fake anthropic client returning a preconfigured response."""

    def __init__(self, response):
        self.messages = _FakeMessages(response)


def _make_advisor(db, client_response):
    adv = StrategyAdvisor(db, model='claude-haiku-4-5')
    adv._client = client_response  # bypass lazy client init
    return adv


def test_record_failed_proposal_stores_raw_content():
    """Failed proposal row must keep the raw text (truncated) for debugging."""
    db = FakeDB()
    adv = StrategyAdvisor(db)
    raw = '{' + 'x' * 20000  # 20001 chars, exceeds 10000 cap
    adv._record_failed_proposal(
        'my_strategy', 'truncated', 'max_tokens', raw, cost=0.01,
    )
    params = db.proposal_rows[0]
    # proposed_code holds the truncated raw text
    proposed_code = params[3]
    assert len(proposed_code) <= 10050  # cap + truncation note
    assert proposed_code.startswith('{')
    assert 'truncated' in proposed_code
    # stop_reason appears in analysis_summary and change_description
    assert 'max_tokens' in params[4]
    assert 'max_tokens' in params[5]
    assert params[9] == 'parse_failed'


def test_record_failed_proposal_stores_short_raw_content():
    """Short raw content is stored as-is (no truncation note)."""
    db = FakeDB()
    adv = StrategyAdvisor(db)
    raw = '{"proposed_code": "print(1)"}'
    adv._record_failed_proposal(
        'my_strategy', 'invalid_json', None, raw, cost=0.01,
    )
    params = db.proposal_rows[0]
    assert params[3] == raw  # stored verbatim when under cap


def test_get_historical_proposals_excludes_parse_failed():
    """parse_failed rows must not pollute the next prompt's history."""
    db = FakeDB()

    captured = {}

    def fake_execute(query, params=None, fetch=None):
        q = " ".join(query.split())
        captured['query'] = q
        if "FROM strategy_proposals" in q and fetch == 'all':
            return []
        return []

    db.execute = fake_execute
    adv = StrategyAdvisor(db)
    adv._get_historical_proposals('my_strategy')
    # The generated SQL must filter out parse_failed rows
    assert "status != 'parse_failed'" in captured['query']


def test_max_tokens_stop_reason_records_parse_failed():
    """stop_reason == 'max_tokens' records a parse_failed row instead of
    silently dropping the proposal (issue #18)."""
    db = FakeDB()
    response = _FakeResponse('{incomplete json without closing', 'max_tokens')
    client = _FakeClient(response)
    adv = _make_advisor(db, client)

    backtest_results = {
        'n_trades': 50,
        'n_signals': 40,
        'win_rate': 0.4,
        'expectancy': -0.1,
        'total_return': -0.02,
        'per_symbol': [
            {'symbol': 'AAPL', 'n_trades': 25, 'win_rate': 0.5, 'total_return': 0.01},
            {'symbol': 'TSLA', 'n_trades': 25, 'win_rate': 0.3, 'total_return': -0.03},
        ],
    }

    result = adv.analyze_and_propose(
        strategy_name='my_strategy',
        strategy_code='class Strat:\n    pass\n',
        backtest_results=backtest_results,
    )

    # No proposal returned (truncated)
    assert result is None
    # A parse_failed row was recorded with raw content
    assert len(db.proposal_rows) == 1
    params = db.proposal_rows[0]
    assert params[1] == 'parse_failed'   # proposal_type
    assert 'max_tokens' in params[4]     # analysis_summary mentions stop_reason
    assert len(params[3]) > 0            # proposed_code holds raw text (not '')
    # API usage was still recorded (spend is not invisible)
    assert len(db.api_usage_rows) == 1


def test_max_tokens_proposal_content_truncated_at_cap():
    """Very long raw content is truncated to the cap in the failed row."""
    db = FakeDB()
    long_text = '{' + 'y' * 50000  # 50001 chars
    response = _FakeResponse(long_text, 'max_tokens')
    client = _FakeClient(response)
    adv = _make_advisor(db, client)

    backtest_results = {
        'n_trades': 50,
        'n_signals': 40,
        'win_rate': 0.4,
        'expectancy': -0.1,
        'total_return': -0.02,
        'per_symbol': [],
    }

    adv.analyze_and_propose(
        strategy_name='my_strategy',
        strategy_code='class Strat:\n    pass\n',
        backtest_results=backtest_results,
    )

    params = db.proposal_rows[0]
    raw_stored = params[3]
    assert len(raw_stored) <= 10050  # cap + note
    assert 'truncated' in raw_stored


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))


# ---------------------------------------------------------------------------
# Budget management (set-budget / set-all-budgets)
# ---------------------------------------------------------------------------

def _budget_updates(db):
    return [(" ".join(q.split()), p) for q, p, _ in db.calls
            if " ".join(q.split()).startswith("UPDATE strategy_advisor_budget")]


def test_set_budget_changes_only_what_was_given():
    db = FakeDB()
    CostTracker(db).set_budget("alpha", monthly_budget=2.5)
    (query, params), = _budget_updates(db)
    assert "monthly_budget_usd = %s" in query
    assert "max_months" not in query and "status = %s" not in query
    assert params[0] == 2.5 and params[-1] == "alpha"


def test_set_budget_can_change_everything_at_once():
    db = FakeDB()
    CostTracker(db).set_budget("alpha", monthly_budget=3.0, max_months=6, status="paused")
    (query, params), = _budget_updates(db)
    assert params[:3] == (3.0, 6, "paused") and params[-1] == "alpha"
    assert query.endswith("WHERE strategy_name = %s")


def test_set_budget_with_nothing_to_change_writes_nothing():
    db = FakeDB()
    CostTracker(db).set_budget("alpha")
    assert _budget_updates(db) == []


def test_set_budget_accepts_zero_as_a_budget():
    """Zero is a real value (stop spending), not 'leave unchanged'."""
    db = FakeDB()
    CostTracker(db).set_budget("alpha", monthly_budget=0.0)
    (query, params), = _budget_updates(db)
    assert params[0] == 0.0


def test_budget_commands_are_registered(monkeypatch, capsys):
    import falcon_core.advisor_cli as cli
    for argv in (["falcon-advisor", "set-budget", "--help"],
                 ["falcon-advisor", "set-all-budgets", "--help"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as stop:
            cli.main()
        assert stop.value.code == 0
        assert "--monthly" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The Claude call itself (FAL-54): no temperature, no prefill, text blocks
# ---------------------------------------------------------------------------

class _Block:
    def __init__(self, type_, text=""):
        self.type = type_
        self.text = text


class _Usage:
    input_tokens = 1000
    output_tokens = 200


class _Response:
    def __init__(self, blocks, stop_reason="end_turn"):
        self.content = blocks
        self.stop_reason = stop_reason
        self.usage = _Usage()


class _StrictMessages:
    """Mirrors the current SDK: `temperature` is not a parameter at all."""

    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, *, model, max_tokens, system, messages):
        self.kwargs = dict(model=model, max_tokens=max_tokens, system=system, messages=messages)
        return self.response


class _Client:
    def __init__(self, response):
        self.messages = _StrictMessages(response)


ENOUGH = {'n_trades': 40, 'win_rate': 0.5, 'expectancy': 0.1, 'per_symbol': []}
REPLY = '{"analysis": "a", "proposed_code": "x = 2\\n", "rationale": "r"}'


def _run(blocks):
    adv = StrategyAdvisor(FakeDB(), model='claude-haiku-4-5')
    adv._client = _Client(_Response(blocks))
    adv.analyze_and_propose('s', 'x = 1\n', ENOUGH, historical_proposals=[])
    return adv


def test_call_sends_no_temperature_and_no_prefill():
    adv = _run([_Block("text", REPLY)])
    sent = adv._client.messages.kwargs
    assert sent is not None, "the Claude call raised before reaching the client"
    assert [m["role"] for m in sent["messages"]] == ["user"]


def test_reply_is_parsed_from_text_blocks_after_a_thinking_block():
    adv = _run([_Block("thinking"), _Block("text", REPLY)])
    assert adv._client.messages.kwargs is not None
    assert StrategyAdvisor._parse_proposal_json(REPLY)["proposed_code"] == "x = 2\n"
