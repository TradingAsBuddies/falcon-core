"""Test BaseStrategyEngine base class."""
import datetime as dt
import pytest

pd = pytest.importorskip("pandas")

from falcon_core.backtesting.engine import BaseStrategyEngine, BacktestResult
from falcon_core.backtesting.strategies.base import (
    BaseStrategy,
    Signal,
    SignalType,
    StrategyParams,
)


class TestStrategy(BaseStrategy):
    """Concrete strategy for testing."""

    name = "test_strategy"

    def generate_signals(self, data):
        return []


class ConcreteEngine(BaseStrategyEngine):
    """Concrete subclass for testing."""

    def load_strategy(self, strategy_name, **kwargs):
        return TestStrategy()


def _make_data(symbol="SPY"):
    """Build a minimal OHLCV DataFrame with a DatetimeIndex."""
    idx = pd.date_range("2026-01-02 09:30", periods=3, freq="5min", tz="UTC")
    return pd.DataFrame({
        'open': [100.0, 101.0, 102.0],
        'high': [101.0, 102.0, 103.0],
        'low': [99.0, 100.0, 101.0],
        'close': [100.5, 101.5, 102.5],
        'volume': [1000, 1100, 1200],
    }, index=idx)


class TestBaseStrategyEngine:
    """Tests for BaseStrategyEngine base class."""

    def test_can_instantiate(self):
        engine = ConcreteEngine()
        assert engine is not None
        assert engine.name == "base_strategy_engine"

    def test_load_strategy_raises_not_implemented(self):
        """Default implementation raises NotImplementedError."""
        engine = BaseStrategyEngine()
        with pytest.raises(NotImplementedError):
            engine.load_strategy("any_name")

    def test_run_delegates_to_simple_backtest_engine(self):
        """run() should delegate to SimpleBacktestEngine."""
        engine = ConcreteEngine()
        strategy = TestStrategy()
        result = engine.run(strategy, _make_data(), symbol="SPY")
        assert result is not None
        assert isinstance(result, BacktestResult)

    def test_run_multiple_delegates(self):
        """run_multiple() should delegate to SimpleBacktestEngine."""
        engine = ConcreteEngine()
        strategy = TestStrategy()
        data_dict = {"SPY": _make_data("SPY"), "QQQ": _make_data("QQQ")}
        results = engine.run_multiple(strategy, data_dict)
        assert len(results) == 2
        assert "SPY" in results
        assert "QQQ" in results
