<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# Crypto Trading System - Copilot Instructions

This is a real-time cryptocurrency trading system with AI-powered stacking ensemble for automated trading decisions.

## Project Context
- **Domain**: Cryptocurrency trading and machine learning
- **Architecture**: Microservices with real-time data processing
- **Tech Stack**: Python, FastAPI, TensorFlow/PyTorch, WebSockets, Redis
- **Trading**: Multi-exchange support with risk management

## Code Style Guidelines
- Follow PEP 8 for Python code formatting
- Use type hints for all function parameters and return values
- Implement comprehensive error handling with custom exceptions
- Use async/await for all I/O operations
- Add docstrings following Google style

## Trading System Principles
- **Safety First**: Always implement paper trading mode first
- **Risk Management**: Include position sizing, stop-loss, and circuit breakers
- **Real-time**: Use WebSockets for live data feeds
- **Ensemble**: Combine multiple ML models with meta-learner
- **Monitoring**: Log all trading decisions and model predictions

## Key Components
1. **Data Pipeline**: Real-time market data collection and preprocessing
2. **ML Models**: LSTM, Random Forest, XGBoost, LightGBM ensemble
3. **Trading Engine**: Order execution with risk controls
4. **Dashboard**: Real-time monitoring interface
5. **Backtesting**: Historical performance analysis

## Security Considerations
- Never commit API keys or secrets
- Use environment variables for sensitive configuration
- Implement rate limiting for API calls
- Validate all external data inputs

When generating code, prioritize:
- Robustness and error handling
- Performance optimization for real-time operations
- Clear separation of concerns
- Comprehensive testing coverage
