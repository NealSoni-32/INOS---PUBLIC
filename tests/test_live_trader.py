"""Safety tests for the live-order arming guard.

These tests never construct a broker client or send an API request.
"""

import pytest

from config.dhan_config import DhanConfig
from execution.live_trader import LiveTrader, LiveTradingDisabled


@pytest.fixture
def sandbox_config() -> DhanConfig:
    return DhanConfig(
        mode="sandbox",
        client_id="test-client",
        access_token="test-token",
        base_url="https://sandbox.dhan.co/v2",
    )


def test_live_order_is_disabled_by_default(sandbox_config: DhanConfig) -> None:
    trader = LiveTrader(config=sandbox_config)

    with pytest.raises(LiveTradingDisabled):
        trader.place_order("NIFTY", "LONG", 1, "ENTRY")

    assert trader._client is None


def test_enabled_flag_alone_does_not_arm_orders(sandbox_config: DhanConfig) -> None:
    trader = LiveTrader(enabled=True, config=sandbox_config)

    with pytest.raises(LiveTradingDisabled):
        trader.place_order("NIFTY", "LONG", 1, "ENTRY")

    assert trader._client is None


def test_confirmation_flag_alone_does_not_arm_orders(sandbox_config: DhanConfig) -> None:
    trader = LiveTrader(confirm_real_money=True, config=sandbox_config)

    with pytest.raises(LiveTradingDisabled):
        trader.place_order("NIFTY", "LONG", 1, "ENTRY")

    assert trader._client is None
