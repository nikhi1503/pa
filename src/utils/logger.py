"""
Logging configuration for the crypto trading system.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from loguru import logger


class InterceptHandler(logging.Handler):
    """Intercept standard logging and redirect to loguru."""
    
    def emit(self, record):
        """Emit log record using loguru."""
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where originated the logged message
        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def setup_logger(config, logger_name: str = "crypto_trading") -> logging.Logger:
    """
    Setup comprehensive logging for the trading system.
    
    Args:
        config: Configuration object
        logger_name: Name for the logger
        
    Returns:
        Configured logger instance
    """
    # Remove default loguru handler
    logger.remove()
    
    # Get logging configuration
    log_level = config.get('general.log_level', 'INFO')
    log_file = config.get('general.log_file', 'logs/trading.log')
    
    # Ensure log directory exists
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Console logging with colors
    logger.add(
        sys.stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
        filter=lambda record: record["level"].no < 40,  # INFO and below
    )
    
    # Error console logging
    logger.add(
        sys.stderr,
        level="ERROR",
        format=(
            "<red>{time:YYYY-MM-DD HH:mm:ss.SSS}</red> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )
    
    # File logging with rotation
    logger.add(
        log_file,
        level=log_level,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
        rotation="100 MB",
        retention="30 days",
        compression="zip",
    )
    
    # Trading-specific log file
    logger.add(
        "logs/trades.log",
        level="INFO",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
        filter=lambda record: "trade" in record["message"].lower() or 
                             record.get("extra", {}).get("component") == "trading",
        rotation="50 MB",
        retention="90 days",
        compression="zip",
    )
    
    # Model predictions log file
    logger.add(
        "logs/predictions.log",
        level="INFO",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
        filter=lambda record: "prediction" in record["message"].lower() or 
                             record.get("extra", {}).get("component") == "models",
        rotation="50 MB",
        retention="30 days",
        compression="zip",
    )
    
    # Error log file
    logger.add(
        "logs/errors.log",
        level="ERROR",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{extra} | "
            "{message}"
        ),
        rotation="10 MB",
        retention="90 days",
        compression="zip",
    )
    
    # Intercept standard library logging
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    
    # Reduce noise from external libraries
    external_loggers = [
        "aiohttp.access",
        "urllib3.connectionpool",
        "websockets.protocol",
        "ccxt.base.exchange",
    ]
    
    for logger_name in external_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    
    # Return standard logger for compatibility
    return logging.getLogger("crypto_trading")


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the specified name."""
    return logging.getLogger(name)


def log_trade(
    action: str,
    symbol: str,
    quantity: float,
    price: float,
    order_id: Optional[str] = None,
    **kwargs
):
    """Log trade execution with structured data."""
    extra_data = {
        "component": "trading",
        "action": action,
        "symbol": symbol,
        "quantity": quantity,
        "price": price,
        "order_id": order_id,
        **kwargs
    }
    
    logger.bind(**extra_data).info(
        f"Trade {action}: {symbol} {quantity} @ {price}"
    )


def log_prediction(
    symbol: str,
    model: str,
    prediction: float,
    confidence: float,
    features: dict,
    **kwargs
):
    """Log model prediction with structured data."""
    extra_data = {
        "component": "models",
        "symbol": symbol,
        "model": model,
        "prediction": prediction,
        "confidence": confidence,
        "features": features,
        **kwargs
    }
    
    logger.bind(**extra_data).info(
        f"Prediction {model}: {symbol} -> {prediction:.4f} (confidence: {confidence:.2f})"
    )


def log_risk_event(
    event_type: str,
    symbol: str,
    current_value: float,
    threshold: float,
    action_taken: str,
    **kwargs
):
    """Log risk management events."""
    extra_data = {
        "component": "risk",
        "event_type": event_type,
        "symbol": symbol,
        "current_value": current_value,
        "threshold": threshold,
        "action_taken": action_taken,
        **kwargs
    }
    
    logger.bind(**extra_data).warning(
        f"Risk Event {event_type}: {symbol} {current_value} > {threshold}, action: {action_taken}"
    )
