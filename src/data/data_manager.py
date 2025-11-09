"""
Real-time data collection and management for cryptocurrency trading.
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import websocket
import ccxt
from concurrent.futures import ThreadPoolExecutor

from ..utils.config import Config


class DataManager:
    """Manages real-time cryptocurrency data collection and processing."""
    
    def __init__(self, config: Config):
        """Initialize data manager."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Data storage
        self.price_data: Dict[str, pd.DataFrame] = {}
        self.real_time_prices: Dict[str, Dict] = {}
        
        # Exchange connections
        self.exchanges: Dict[str, ccxt.Exchange] = {}
        self.websockets: Dict[str, Any] = {}
        
        # Configuration
        self.trading_pairs = config.get_trading_pairs()
        self.timeframes = config.get('data.timeframes', ['1m', '5m', '15m', '1h'])
        
        # Control flags
        self.running = False
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    async def initialize(self) -> None:
        """Initialize data manager components."""
        try:
            self.logger.info("Initializing Data Manager...")
            
            # Initialize exchanges
            await self._initialize_exchanges()
            
            # Load historical data
            await self._load_historical_data()
            
            self.logger.info("Data Manager initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Data Manager: {e}")
            raise
            
    async def _initialize_exchanges(self) -> None:
        """Initialize exchange connections."""
        exchange_configs = self.config.get('exchanges', {})
        
        for exchange_name, exchange_config in exchange_configs.items():
            try:
                # Get exchange class
                exchange_class = getattr(ccxt, exchange_name)
                
                # Get API credentials
                credentials = self.config.get_exchange_config(exchange_name)
                
                # Create exchange instance
                exchange = exchange_class({
                    'apiKey': credentials.get('api_key'),
                    'secret': credentials.get('secret'),
                    'password': credentials.get('passphrase'),
                    'sandbox': exchange_config.get('testnet', True),
                    'enableRateLimit': True,
                    'rateLimit': exchange_config.get('rate_limit', 1200),
                })
                
                # Test connection
                await asyncio.get_event_loop().run_in_executor(
                    self.executor, exchange.load_markets
                )
                
                self.exchanges[exchange_name] = exchange
                self.logger.info(f"Connected to {exchange_name} exchange")
                
            except Exception as e:
                self.logger.error(f"Failed to connect to {exchange_name}: {e}")
                
    async def _load_historical_data(self) -> None:
        """Load historical price data for all trading pairs."""
        for pair in self.trading_pairs:
            for timeframe in self.timeframes:
                try:
                    # Use primary exchange (first in list)
                    exchange_name = list(self.exchanges.keys())[0]
                    exchange = self.exchanges[exchange_name]
                    
                    # Fetch historical data
                    since = int((datetime.now() - timedelta(days=30)).timestamp() * 1000)
                    
                    ohlcv = await asyncio.get_event_loop().run_in_executor(
                        self.executor,
                        exchange.fetch_ohlcv,
                        pair,
                        timeframe,
                        since
                    )
                    
                    # Convert to DataFrame
                    df = pd.DataFrame(
                        ohlcv,
                        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                    )
                    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                    df.set_index('timestamp', inplace=True)
                    
                    # Add technical indicators
                    df = self._add_technical_indicators(df)
                    
                    # Store data
                    key = f"{pair}_{timeframe}"
                    self.price_data[key] = df
                    
                    self.logger.info(f"Loaded {len(df)} bars for {pair} ({timeframe})")
                    
                except Exception as e:
                    self.logger.error(f"Failed to load historical data for {pair} ({timeframe}): {e}")
                    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to price data."""
        try:
            # Simple moving averages
            df['sma_10'] = df['close'].rolling(window=10).mean()
            df['sma_20'] = df['close'].rolling(window=20).mean()
            df['sma_50'] = df['close'].rolling(window=50).mean()
            
            # Exponential moving averages
            df['ema_12'] = df['close'].ewm(span=12).mean()
            df['ema_26'] = df['close'].ewm(span=26).mean()
            
            # RSI
            df['rsi_14'] = self._calculate_rsi(df['close'], 14)
            
            # MACD
            df['macd'] = df['ema_12'] - df['ema_26']
            df['macd_signal'] = df['macd'].ewm(span=9).mean()
            df['macd_histogram'] = df['macd'] - df['macd_signal']
            
            # Bollinger Bands
            bb_period = 20
            bb_std = 2
            df['bb_middle'] = df['close'].rolling(window=bb_period).mean()
            bb_std_dev = df['close'].rolling(window=bb_period).std()
            df['bb_upper'] = df['bb_middle'] + (bb_std_dev * bb_std)
            df['bb_lower'] = df['bb_middle'] - (bb_std_dev * bb_std)
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # Price change indicators
            df['price_change'] = df['close'].pct_change()
            df['price_change_1h'] = df['close'].pct_change(periods=60)  # For 1m data
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error adding technical indicators: {e}")
            return df
            
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
        
    async def start(self) -> None:
        """Start real-time data collection."""
        self.running = True
        self.logger.info("Starting real-time data collection...")
        
        # Start WebSocket connections for real-time data
        tasks = [
            asyncio.create_task(self._start_websocket_feeds()),
            asyncio.create_task(self._update_historical_data()),
        ]
        
        await asyncio.gather(*tasks)
        
    async def _start_websocket_feeds(self) -> None:
        """Start WebSocket feeds for real-time price updates."""
        # This is a simplified implementation
        # In production, you'd use exchange-specific WebSocket APIs
        while self.running:
            try:
                for exchange_name, exchange in self.exchanges.items():
                    for pair in self.trading_pairs:
                        # Fetch current ticker
                        ticker = await asyncio.get_event_loop().run_in_executor(
                            self.executor,
                            exchange.fetch_ticker,
                            pair
                        )
                        
                        # Update real-time prices
                        self.real_time_prices[pair] = {
                            'symbol': pair,
                            'price': ticker['last'],
                            'bid': ticker['bid'],
                            'ask': ticker['ask'],
                            'volume': ticker['baseVolume'],
                            'timestamp': datetime.now(),
                            'exchange': exchange_name
                        }
                        
                await asyncio.sleep(1)  # Update every second
                
            except Exception as e:
                self.logger.error(f"Error in WebSocket feed: {e}")
                await asyncio.sleep(5)
                
    async def _update_historical_data(self) -> None:
        """Periodically update historical data."""
        while self.running:
            try:
                # Update every 5 minutes
                await asyncio.sleep(300)
                
                for pair in self.trading_pairs:
                    for timeframe in self.timeframes:
                        await self._update_pair_data(pair, timeframe)
                        
            except Exception as e:
                self.logger.error(f"Error updating historical data: {e}")
                
    async def _update_pair_data(self, pair: str, timeframe: str) -> None:
        """Update data for a specific pair and timeframe."""
        try:
            key = f"{pair}_{timeframe}"
            exchange_name = list(self.exchanges.keys())[0]
            exchange = self.exchanges[exchange_name]
            
            # Get last timestamp
            if key in self.price_data and not self.price_data[key].empty:
                last_timestamp = self.price_data[key].index[-1]
                since = int(last_timestamp.timestamp() * 1000)
            else:
                since = int((datetime.now() - timedelta(hours=24)).timestamp() * 1000)
            
            # Fetch new data
            ohlcv = await asyncio.get_event_loop().run_in_executor(
                self.executor,
                exchange.fetch_ohlcv,
                pair,
                timeframe,
                since
            )
            
            if ohlcv:
                # Convert to DataFrame
                new_df = pd.DataFrame(
                    ohlcv,
                    columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
                )
                new_df['timestamp'] = pd.to_datetime(new_df['timestamp'], unit='ms')
                new_df.set_index('timestamp', inplace=True)
                
                # Add technical indicators
                new_df = self._add_technical_indicators(new_df)
                
                # Merge with existing data
                if key in self.price_data:
                    # Remove overlapping data and append new
                    self.price_data[key] = pd.concat([
                        self.price_data[key][self.price_data[key].index < new_df.index[0]],
                        new_df
                    ]).drop_duplicates()
                else:
                    self.price_data[key] = new_df
                    
                self.logger.debug(f"Updated {len(new_df)} bars for {key}")
                
        except Exception as e:
            self.logger.error(f"Failed to update {pair} ({timeframe}): {e}")
            
    def get_latest_price(self, symbol: str) -> Optional[Dict]:
        """Get latest price for a symbol."""
        return self.real_time_prices.get(symbol)
        
    def get_historical_data(self, symbol: str, timeframe: str = '1h', periods: int = 100) -> pd.DataFrame:
        """Get historical data for a symbol."""
        key = f"{symbol}_{timeframe}"
        if key in self.price_data:
            return self.price_data[key].tail(periods).copy()
        return pd.DataFrame()
        
    def get_features_for_prediction(self, symbol: str, timeframe: str = '1h') -> np.ndarray:
        """Get feature matrix for ML predictions."""
        df = self.get_historical_data(symbol, timeframe, 100)
        
        if df.empty:
            return np.array([])
            
        # Select feature columns
        feature_columns = [
            'open', 'high', 'low', 'close', 'volume',
            'sma_10', 'sma_20', 'sma_50',
            'ema_12', 'ema_26',
            'rsi_14', 'macd', 'macd_signal',
            'bb_upper', 'bb_middle', 'bb_lower',
            'volume_ratio', 'price_change'
        ]
        
        # Filter available columns
        available_columns = [col for col in feature_columns if col in df.columns]
        
        # Get feature matrix and handle NaN values
        features = df[available_columns].fillna(0).values
        
        # Normalize features (simple min-max scaling)
        if len(features) > 0:
            features = (features - np.min(features, axis=0)) / (
                np.max(features, axis=0) - np.min(features, axis=0) + 1e-8
            )
            
        return features
        
    async def shutdown(self) -> None:
        """Shutdown data manager."""
        self.logger.info("Shutting down Data Manager...")
        self.running = False
        
        # Close exchange connections
        for exchange in self.exchanges.values():
            if hasattr(exchange, 'close'):
                await exchange.close()
                
        # Close WebSocket connections
        for ws in self.websockets.values():
            if hasattr(ws, 'close'):
                ws.close()
                
        self.executor.shutdown(wait=True)
        self.logger.info("Data Manager shutdown complete")
