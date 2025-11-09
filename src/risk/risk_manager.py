"""
Risk management system for the crypto trading platform.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import numpy as np

from ..utils.config import Config


class RiskManager:
    """Risk management system for trading operations."""
    
    def __init__(self, config: Config):
        """Initialize risk manager."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Risk parameters
        self.max_position_size = config.get('trading.max_position_size', 0.1)
        self.max_daily_loss = config.get('trading.max_daily_loss', 0.05)
        self.max_open_positions = config.get('trading.max_open_positions', 5)
        self.stop_loss_pct = config.get('trading.risk_management.stop_loss_pct', 0.02)
        self.take_profit_pct = config.get('trading.risk_management.take_profit_pct', 0.04)
        
        # Risk state
        self.daily_loss = 0.0
        self.risk_events: list = []
        self.circuit_breaker_active = False
        
    async def initialize(self) -> None:
        """Initialize risk manager."""
        self.logger.info("Risk Manager initialized")
        
    async def check_trade_risk(self, symbol: str, prediction: float, 
                             price: float, portfolio_value: float) -> Dict[str, Any]:
        """Check if a trade passes risk criteria."""
        
        # Circuit breaker check
        if self.circuit_breaker_active:
            return {
                'approved': False,
                'reason': 'Circuit breaker active'
            }
            
        # Daily loss limit check
        if abs(self.daily_loss) >= self.max_daily_loss * portfolio_value:
            return {
                'approved': False,
                'reason': f'Daily loss limit exceeded: {self.daily_loss:.2f}'
            }
            
        # Position size check
        max_trade_value = portfolio_value * self.max_position_size
        if price * 1 > max_trade_value:  # Simplified check
            return {
                'approved': False,
                'reason': f'Trade size exceeds position limit'
            }
            
        return {
            'approved': True,
            'reason': 'Risk checks passed'
        }
        
    async def calculate_position_size(self, symbol: str, price: float, 
                                    available_balance: float) -> float:
        """Calculate appropriate position size."""
        
        # Maximum position value
        max_position_value = available_balance * self.max_position_size
        
        # Calculate quantity
        max_quantity = max_position_value / price
        
        # Apply additional risk factors
        risk_adjusted_quantity = max_quantity * 0.8  # 20% safety buffer
        
        return max(0.0, risk_adjusted_quantity)
        
    async def check_daily_limits(self, daily_pnl: float, portfolio_value: float) -> None:
        """Check daily risk limits."""
        self.daily_loss = min(0.0, daily_pnl)
        
        # Activate circuit breaker if daily loss limit exceeded
        if abs(self.daily_loss) >= self.max_daily_loss * portfolio_value:
            if not self.circuit_breaker_active:
                self.circuit_breaker_active = True
                self.logger.warning(f"Circuit breaker activated - Daily loss: {self.daily_loss:.2f}")
                
    def get_risk_metrics(self) -> Dict[str, Any]:
        """Get current risk metrics."""
        return {
            'daily_loss': self.daily_loss,
            'circuit_breaker_active': self.circuit_breaker_active,
            'max_daily_loss': self.max_daily_loss,
            'max_position_size': self.max_position_size,
            'risk_events_count': len(self.risk_events)
        }
