# Real-Time Crypto Trading with AI-Powered Stacking Ensemble

A sophisticated cryptocurrency trading system that leverages multiple machine learning models in a stacking ensemble to make real-time trading decisions.

## Features

- **Real-time Data Pipeline**: Live cryptocurrency price feeds from multiple exchanges
- **AI-Powered Ensemble**: Stacking ensemble with LSTM, Random Forest, XGBoost, and more
- **Risk Management**: Advanced position sizing, stop-loss, and portfolio management
- **Real-time Dashboard**: Live monitoring and trading interface
- **Backtesting Engine**: Historical performance analysis and strategy optimization
- **Multi-Exchange Support**: Binance, Coinbase Pro, Kraken, and more

## Architecture

```
├── src/
│   ├── data/          # Data collection and preprocessing
│   ├── models/        # Individual ML models
│   ├── ensemble/      # Stacking ensemble implementation
│   ├── trading/       # Trading engine and execution
│   ├── risk/          # Risk management system
│   ├── api/           # REST API endpoints
│   ├── dashboard/     # Real-time dashboard
│   └── utils/         # Utility functions
├── data/              # Data storage
├── config/            # Configuration files
└── tests/             # Test suites
```

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Run the System**:
   ```bash
   python main.py
   ```

4. **Access Dashboard**:
   Open http://localhost:8501 for the trading dashboard

## Configuration

Configure your trading parameters in `config/config.yaml`:
- Exchange API credentials
- Trading pairs and strategies
- Risk management parameters
- Model hyperparameters

## Models Included

1. **LSTM Neural Network** - Time series pattern recognition
2. **Random Forest** - Ensemble decision trees
3. **XGBoost** - Gradient boosting
4. **LightGBM** - Efficient gradient boosting
5. **Support Vector Regression** - Non-linear regression
6. **Meta-Learner** - Stacking ensemble coordinator

## Safety Features

- **Paper Trading Mode** - Test without real money
- **Risk Limits** - Maximum position sizes and drawdown protection
- **Circuit Breakers** - Automatic shutdown on anomalies
- **Audit Trail** - Complete logging of all decisions

## License

MIT License - See LICENSE file for details
# pa
# pa
