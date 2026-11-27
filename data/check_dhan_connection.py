"""Manual connection check: verify credentials, token life, and data sources.

Not a pytest test — it talks to the real Dhan API. Run it directly:

    python data/check_dhan_connection.py            # sandbox (default)
    python data/check_dhan_connection.py --mode live

It reports which host you're pointed at, how long the access token has left,
whether Dhan returns usable candles, and whether the Yahoo fallback works.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script from anywhere in the repo.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.dhan_config import DhanConfigError, load_dhan_config  # noqa: E402
from config.logging_setup import setup_logging  # noqa: E402
from data.dhan_fetcher import DhanAuthError, DhanDataError, DhanFetcher  # noqa: E402


def main() -> int:
    """Run the connection check.

    Returns:
        0 if credentials work and some data source is usable, else 1.
    """
    parser = argparse.ArgumentParser(description="Check the Dhan connection.")
    parser.add_argument("--mode", choices=["sandbox", "live"], default=None, help="override $DHAN_MODE")
    parser.add_argument("--symbol", default="NIFTY", help="symbol to sample (default NIFTY)")
    args = parser.parse_args()

    setup_logging()

    print("=" * 66)
    print("  DHAN CONNECTION CHECK")
    print("=" * 66)

    try:
        config = load_dhan_config(args.mode)
    except DhanConfigError as exc:
        print(f"  Config error: {exc}")
        return 1

    print(f"  Mode:            {config.mode}")
    print(f"  Host:            {config.base_url}")
    print(f"  Client ID:       {config.client_id}")

    try:
        print(f"  Token expires:   {config.token_expiry:%Y-%m-%d %H:%M:%S} UTC (in {config.time_to_expiry})")
        print(f"  Expired:         {config.is_expired}")
        print(f"  Auto-renewable:  {config.can_auto_refresh()}")
    except DhanConfigError as exc:
        print(f"  Token unreadable: {exc}")
        return 1

    fetcher = DhanFetcher(config=config)

    print("\n  Authenticating...")
    try:
        fetcher.authenticate()
        print("  OK - credentials accepted.")
    except DhanAuthError as exc:
        print(f"  FAILED - {exc}")
        return 1

    print(f"\n  Fetching {args.symbol} 5m candles (raw, straight from Dhan)...")
    try:
        raw = fetcher._fetch_from_dhan(args.symbol, "5m", 5)
        unusable = fetcher._describe_coverage(raw, 5)
        print(f"  Dhan returned {len(raw)} candle(s).")
        if unusable:
            print(f"  NOT USABLE: {unusable}")
            if config.is_sandbox:
                print("  This is expected: the sandbox serves canned mock data.")
        else:
            print(f"  Usable. Latest close: {raw['close'].iloc[-1]:,.2f}")
    except (DhanDataError, DhanAuthError) as exc:
        print(f"  Dhan fetch failed: {exc}")

    print(f"\n  Fetching {args.symbol} 5m candles (normal path, fallback allowed)...")
    try:
        df = fetcher.fetch_historical(args.symbol, "5m", days=5, force_refresh=True)
    except (DhanDataError, ValueError) as exc:
        print(f"  FAILED - no usable data from any source: {exc}")
        return 1

    if df.empty:
        print("  FAILED - no candles returned.")
        return 1

    print(f"  OK - {len(df)} candle(s), {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Latest close: {df['close'].iloc[-1]:,.2f}")
    print("\n  Last 3 candles:")
    print(df.tail(3).to_string(index=False))
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
