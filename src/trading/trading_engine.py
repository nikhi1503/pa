"""
Trading engine for executing trades based on ensemble predictions.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from enum import Enum
import json

from ..utils.config import Config
from ..data.data_manager import DataManager
from ..ensemble.ensemble_manager import EnsembleManager
from ..risk.risk_manager import RiskManager


class OrderType(Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"


class OrderSide(Enum):
    """Order sides."""
    BUY = "buy"
    SELL = "sell"


class Order:
    """Trading order representation."""
    
    def __init__(self, symbol: str, side: OrderSide, order_type: OrderType, 
                 quantity: float, price: Optional[float] = None):
        self.id = f"{symbol}_{side.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.symbol = symbol
        self.side = side
        self.order_type = order_type
        self.quantity = quantity
        self.price = price
        self.status = "pending"
        self.created_at = datetime.now()
        self.filled_at = None
        self.filled_quantity = 0.0
        self.filled_price = 0.0


class Position:
    """Trading position representation."""
    
    def __init__(self, symbol: str, quantity: float, entry_price: float):
        self.symbol = symbol
        self.quantity = quantity
        self.entry_price = entry_price
        self.current_price = entry_price
        self.unrealized_pnl = 0.0
        self.opened_at = datetime.now()
        
    def update_price(self, new_price: float):
        """Update position with new price."""
        self.current_price = new_price
        self.unrealized_pnl = (new_price - self.entry_price) * self.quantity


class TradingEngine:
    """Main trading engine for executing algorithmic trades."""
    
    def __init__(self, config: Config, data_manager: DataManager, 
                 ensemble_manager: EnsembleManager):
        """Initialize trading engine."""
        self.config = config
        self.data_manager = data_manager
        self.ensemble_manager = ensemble_manager
        self.logger = logging.getLogger(__name__)
        
        # Trading state
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.portfolio_value = 10000.0  # Starting capital
        self.available_balance = self.portfolio_value
        
        # Risk management
        self.risk_manager = RiskManager(config)
        
        # Trading configuration
        self.paper_trading = config.is_paper_trading()
        self.trading_pairs = config.get_trading_pairs()
        self.max_positions = config.get('trading.max_open_positions', 5)
        self.prediction_threshold = config.get('ensemble.prediction_threshold', 0.6)
        
        # Control flags
        self.running = False
        self.trading_enabled = True
        
        # Performance tracking
        self.trade_history: List[Dict] = []
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        
    async def initialize(self) -> None:
        """Initialize trading engine."""
        try:
            self.logger.info("Initializing Trading Engine...")
            
            # Initialize risk manager
            await self.risk_manager.initialize()
            
            # Load any existing positions/orders
            await self._load_trading_state()
            
            self.logger.info(f"Trading Engine initialized - Paper Trading: {self.paper_trading}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Trading Engine: {e}")
            raise
            
    async def _load_trading_state(self) -> None:
        """Load existing trading state from storage."""
        # In production, load from database
        self.logger.info("Loading trading state...")
        
    async def start(self) -> None:
        """Start the trading engine."""
        self.running = True
        self.logger.info("Starting Trading Engine...")
        
        # Start trading loop
        trading_task = asyncio.create_task(self._trading_loop())
        monitoring_task = asyncio.create_task(self._monitoring_loop())
        
        await asyncio.gather(trading_task, monitoring_task)
        
    async def _trading_loop(self) -> None:
        """Main trading decision loop."""
        while self.running:
            try:
                if not self.trading_enabled:
                    await asyncio.sleep(10)
                    continue
                    
                # Process each trading pair
                for symbol in self.trading_pairs:
                    await self._process_trading_pair(symbol)
                    
                # Update portfolio
                await self._update_portfolio()
                
                await asyncio.sleep(5)  # Trading decisions every 5 seconds
                
            except Exception as e:
                self.logger.error(f"Error in trading loop: {e}")
                await asyncio.sleep(30)
                
    async def _process_trading_pair(self, symbol: str) -> None:
        """Process trading decisions for a specific pair."""
        try:
            # Get latest data
            historical_data = self.data_manager.get_historical_data(symbol, '1h', 100)
            if historical_data.empty:
                return
                
            # Get features for prediction
            features = self.data_manager.get_features_for_prediction(symbol)
            if len(features) == 0:
                return
                
            # Get ensemble prediction
            prediction_result = await self.ensemble_manager.predict(features)
            
            if prediction_result['status'] != 'success':
                return
                
            prediction = prediction_result['ensemble_prediction']
            confidence = prediction_result['confidence']
            
            # Check if confidence meets threshold
            if confidence < self.prediction_threshold:
                self.logger.debug(f"{symbol}: Low confidence prediction ({confidence:.2f})")
                return
                
            # Get current price
            current_price_data = self.data_manager.get_latest_price(symbol)
            if not current_price_data:
                return
                
            current_price = current_price_data['price']
            
            # Make trading decision
            await self._make_trading_decision(symbol, prediction, confidence, current_price)
            
        except Exception as e:
            self.logger.error(f"Error processing {symbol}: {e}")
            
    async def _make_trading_decision(self, symbol: str, prediction: float, 
                                   confidence: float, current_price: float) -> None:
        """Make trading decision based on prediction."""
        try:
            # Get current position
            current_position = self.positions.get(symbol)
            
            # Risk checks
            risk_check = await self.risk_manager.check_trade_risk(
                symbol, prediction, current_price, self.portfolio_value
            )
            
            if not risk_check['approved']:
                self.logger.info(f"Trade rejected by risk manager: {risk_check['reason']}")
                return
                
            # Decision logic
            if prediction > 0.02 and confidence > 0.7:  # Strong buy signal
                if current_position is None or current_position.quantity <= 0:
                    await self._place_buy_order(symbol, current_price, confidence)
                    
            elif prediction < -0.02 and confidence > 0.7:  # Strong sell signal
                if current_position is not None and current_position.quantity > 0:
                    await self._place_sell_order(symbol, current_price, confidence)
                    
            # Update stop losses and take profits
            if current_position is not None:
                await self._update_position_orders(symbol, current_position, current_price)
                
        except Exception as e:
            self.logger.error(f"Error in trading decision for {symbol}: {e}")
            
    async def _place_buy_order(self, symbol: str, price: float, confidence: float) -> None:
        """Place a buy order."""
        try:
            # Calculate position size
            position_size = await self.risk_manager.calculate_position_size(
                symbol, price, self.available_balance
            )
            
            if position_size <= 0:
                return
                
            # Create order
            order = Order(symbol, OrderSide.BUY, OrderType.MARKET, position_size, price)
            
            # Execute order
            if self.paper_trading:
                await self._execute_paper_order(order)
            else:
                await self._execute_real_order(order)
                
            self.logger.info(f"BUY order placed: {symbol} {position_size} @ {price} "
                           f"(confidence: {confidence:.2f})")
                           
        except Exception as e:
            self.logger.error(f"Error placing buy order for {symbol}: {e}")
            
    async def _place_sell_order(self, symbol: str, price: float, confidence: float) -> None:
        """Place a sell order."""
        try:
            position = self.positions.get(symbol)
            if not position or position.quantity <= 0:
                return
                
            # Create order to close position
            order = Order(symbol, OrderSide.SELL, OrderType.MARKET, position.quantity, price)
            
            # Execute order
            if self.paper_trading:
                await self._execute_paper_order(order)
            else:
                await self._execute_real_order(order)
                
            self.logger.info(f"SELL order placed: {symbol} {position.quantity} @ {price} "
                           f"(confidence: {confidence:.2f})")
                           
        except Exception as e:
            self.logger.error(f"Error placing sell order for {symbol}: {e}")
            
    async def _execute_paper_order(self, order: Order) -> None:
        """Execute order in paper trading mode."""
        try:
            # Simulate order execution
            order.status = "filled"
            order.filled_at = datetime.now()
            order.filled_quantity = order.quantity
            order.filled_price = order.price
            
            # Update position
            if order.side == OrderSide.BUY:
                if order.symbol in self.positions:
                    # Add to existing position
                    pos = self.positions[order.symbol]
                    new_quantity = pos.quantity + order.quantity
                    new_avg_price = ((pos.quantity * pos.entry_price) + 
                                   (order.quantity * order.price)) / new_quantity
                    pos.quantity = new_quantity
                    pos.entry_price = new_avg_price
                else:
                    # Create new position
                    self.positions[order.symbol] = Position(
                        order.symbol, order.quantity, order.price
                    )
                    
                # Update balance
                self.available_balance -= order.quantity * order.price
                
            elif order.side == OrderSide.SELL:
                if order.symbol in self.positions:
                    pos = self.positions[order.symbol]
                    pos.quantity -= order.quantity
                    
                    # Calculate realized PnL
                    realized_pnl = (order.price - pos.entry_price) * order.quantity
                    self.total_pnl += realized_pnl
                    
                    # Update balance
                    self.available_balance += order.quantity * order.price
                    
                    # Remove position if fully closed
                    if pos.quantity <= 0:
                        del self.positions[order.symbol]
                        
            # Store order
            self.orders[order.id] = order
            
            # Add to trade history
            self.trade_history.append({
                'timestamp': order.filled_at.isoformat(),
                'symbol': order.symbol,
                'side': order.side.value,
                'quantity': order.filled_quantity,
                'price': order.filled_price,
                'order_type': order.order_type.value
            })
            
            self.logger.info(f"Paper order executed: {order.id}")
            
        except Exception as e:
            self.logger.error(f"Error executing paper order: {e}")
            order.status = "failed"
            
    async def _execute_real_order(self, order: Order) -> None:
        """Execute order on real exchange."""
        # This would integrate with actual exchange APIs
        self.logger.warning("Real trading not implemented - use paper trading mode")
        order.status = "failed"
        
    async def _update_position_orders(self, symbol: str, position: Position, 
                                    current_price: float) -> None:
        """Update stop loss and take profit orders for position."""
        try:
            # Get risk management parameters
            stop_loss_pct = self.config.get('trading.risk_management.stop_loss_pct', 0.02)
            take_profit_pct = self.config.get('trading.risk_management.take_profit_pct', 0.04)
            
            # Calculate stop loss and take profit prices
            if position.quantity > 0:  # Long position
                stop_loss_price = position.entry_price * (1 - stop_loss_pct)
                take_profit_price = position.entry_price * (1 + take_profit_pct)
                
                # Check if stop loss triggered
                if current_price <= stop_loss_price:
                    await self._place_sell_order(symbol, current_price, 1.0)
                    self.logger.warning(f"Stop loss triggered for {symbol} at {current_price}")
                    
                # Check if take profit triggered
                elif current_price >= take_profit_price:
                    await self._place_sell_order(symbol, current_price, 1.0)
                    self.logger.info(f"Take profit triggered for {symbol} at {current_price}")
                    
        except Exception as e:
            self.logger.error(f"Error updating position orders for {symbol}: {e}")
            
    async def _monitoring_loop(self) -> None:
        """Monitor positions and portfolio."""
        while self.running:
            try:
                # Update position prices and PnL
                for symbol, position in self.positions.items():
                    current_price_data = self.data_manager.get_latest_price(symbol)
                    if current_price_data:
                        position.update_price(current_price_data['price'])
                        
                # Check daily limits
                await self.risk_manager.check_daily_limits(self.daily_pnl, self.portfolio_value)
                
                await asyncio.sleep(30)  # Monitor every 30 seconds
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(60)
                
    async def _update_portfolio(self) -> None:
        """Update portfolio value and metrics."""
        try:
            # Calculate current portfolio value
            total_position_value = sum(
                pos.quantity * pos.current_price for pos in self.positions.values()
            )
            self.portfolio_value = self.available_balance + total_position_value
            
            # Calculate unrealized PnL
            unrealized_pnl = sum(pos.unrealized_pnl for pos in self.positions.values())
            
            # Update daily PnL (simplified)
            self.daily_pnl = unrealized_pnl + self.total_pnl
            
        except Exception as e:
            self.logger.error(f"Error updating portfolio: {e}")
            
    def get_portfolio_status(self) -> Dict[str, Any]:
        """Get current portfolio status."""
        return {
            'portfolio_value': self.portfolio_value,
            'available_balance': self.available_balance,
            'total_pnl': self.total_pnl,
            'daily_pnl': self.daily_pnl,
            'open_positions': len(self.positions),
            'positions': {
                symbol: {
                    'quantity': pos.quantity,
                    'entry_price': pos.entry_price,
                    'current_price': pos.current_price,
                    'unrealized_pnl': pos.unrealized_pnl
                }
                for symbol, pos in self.positions.items()
            },
            'recent_trades': self.trade_history[-10:] if self.trade_history else []
        }
        
    async def shutdown(self) -> None:
        """Shutdown trading engine."""
        self.logger.info("Shutting down Trading Engine...")
        self.running = False
        
        # Close all positions if needed
        if self.paper_trading:
            for symbol in list(self.positions.keys()):
                position = self.positions[symbol]
                if position.quantity > 0:
                    current_price_data = self.data_manager.get_latest_price(symbol)
                    if current_price_data:
                        await self._place_sell_order(
                            symbol, current_price_data['price'], 1.0
                        )
                        
        # Save trading state
        await self._save_trading_state()
        
        self.logger.info("Trading Engine shutdown complete")
        
    async def _save_trading_state(self) -> None:
        """Save trading state to storage."""
        # In production, save to database
        self.logger.info("Saving trading state...")
