# INOS

INOS is a Python-based algorithmic trading research platform focused on Indian markets. It brings together strategy development, historical backtesting, market-data workflows, risk controls, paper-trading components, and a Streamlit dashboard.

> **Research software only.** INOS is not investment advice. Backtests do not predict future results. Live execution is not production-ready and must not be used with real money.

## Features

- Modular trading-strategy implementations and a strategy registry.
- Event-driven backtesting with configurable transaction costs and slippage.
- Market-data ingestion, validation, and point-in-time data utilities.
- Research and statistical-analysis components for evaluating strategies.
- Risk-management and paper-trading modules.
- Streamlit dashboard for inspecting the platform.

## Requirements

- Python 3.12+
- Windows, macOS, or Linux

Some broker-connected features require Dhan credentials. Credentials are not required to inspect the source code. Never commit `.env` or real API credentials.

## Setup

```bash
git clone https://github.com/NealSoni-32/INOS---PUBLIC.git
cd INOS---PUBLIC
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py --help
```

To launch the dashboard, use the dashboard command exposed by the CLI or run the Streamlit application directly:

```bash
streamlit run dashboard/app.py
```

## Tests

```bash
python -m pytest tests/test_*.py
```

Certain integrations and historical-data workflows require local data or broker credentials and may not run in a clean environment.

## Safety and limitations

- Live trading is not approved for real-money use.
- Broker order execution, fills, reconciliation, and protective controls require further validation.
- Market data availability, instrument specifications, fees, and taxes can change. Verify them independently.
- This project is provided for education and research. You are responsible for any use of the software.

## Contributing

Issues and pull requests are welcome. Please include reproducible steps and tests for bug fixes or new features.

## License

No open-source license has been applied yet. Until a license is added, standard copyright applies and reuse, modification, and redistribution are not granted by default.
