"""
FastAPI server for the crypto trading system.
"""

import asyncio
import logging
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn
import json

from ..utils.config import Config
from ..data.data_manager import DataManager
from ..ensemble.ensemble_manager import EnsembleManager
from ..trading.trading_engine import TradingEngine


class APIServer:
    """FastAPI server for the trading system."""
    
    def __init__(self, config: Config, data_manager: DataManager,
                 ensemble_manager: EnsembleManager, trading_engine: TradingEngine):
        """Initialize API server."""
        self.config = config
        self.data_manager = data_manager
        self.ensemble_manager = ensemble_manager
        self.trading_engine = trading_engine
        self.logger = logging.getLogger(__name__)
        
        # FastAPI app
        self.app = FastAPI(
            title="Crypto Trading System API",
            description="Real-time crypto trading with AI-powered ensemble",
            version="1.0.0"
        )
        
        # Configure CORS
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=config.get('api.cors_origins', ['*']),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Setup routes
        self._setup_routes()
        
        # WebSocket connections
        self.websocket_connections: List[WebSocket] = []
        
    def _setup_routes(self):
        """Setup API routes."""
        
        @self.app.get("/")
        async def root():
            """API root endpoint."""
            return {
                "message": "Crypto Trading System API",
                "status": "running",
                "timestamp": str(asyncio.get_event_loop().time())
            }
            
        @self.app.get("/health")
        async def health_check():
            """Health check endpoint."""
            return {
                "status": "healthy",
                "data_manager": "connected" if self.data_manager.running else "disconnected",
                "ensemble": "ready" if self.ensemble_manager else "not_ready",
                "trading": "active" if self.trading_engine.running else "inactive"
            }
            
        @self.app.get("/portfolio")
        async def get_portfolio():
            """Get portfolio status."""
            try:
                return self.trading_engine.get_portfolio_status()
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/positions")
        async def get_positions():
            """Get current positions."""
            try:
                portfolio = self.trading_engine.get_portfolio_status()
                return portfolio.get('positions', {})
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/prices/{symbol}")
        async def get_price(symbol: str):
            """Get latest price for a symbol."""
            try:
                price_data = self.data_manager.get_latest_price(symbol)
                if not price_data:
                    raise HTTPException(status_code=404, detail="Symbol not found")
                return price_data
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/prices")
        async def get_all_prices():
            """Get latest prices for all symbols."""
            try:
                prices = {}
                for symbol in self.config.get_trading_pairs():
                    price_data = self.data_manager.get_latest_price(symbol)
                    if price_data:
                        prices[symbol] = price_data
                return prices
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/historical/{symbol}")
        async def get_historical_data(symbol: str, timeframe: str = "1h", periods: int = 100):
            """Get historical data for a symbol."""
            try:
                data = self.data_manager.get_historical_data(symbol, timeframe, periods)
                if data.empty:
                    raise HTTPException(status_code=404, detail="No data found")
                    
                # Convert to JSON-serializable format
                return {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "data": data.tail(periods).to_dict('records')
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/predictions/{symbol}")
        async def get_prediction(symbol: str):
            """Get ensemble prediction for a symbol."""
            try:
                features = self.data_manager.get_features_for_prediction(symbol)
                if len(features) == 0:
                    raise HTTPException(status_code=404, detail="No feature data available")
                    
                prediction = await self.ensemble_manager.predict(features)
                prediction['symbol'] = symbol
                prediction['timestamp'] = str(asyncio.get_event_loop().time())
                
                return prediction
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/models/status")
        async def get_model_status():
            """Get status of all models."""
            try:
                return self.ensemble_manager.get_model_status()
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.post("/models/retrain")
        async def retrain_models():
            """Trigger model retraining."""
            try:
                # This would typically get fresh data
                # For now, return a placeholder response
                return {"message": "Retraining initiated", "status": "pending"}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/trades/history")
        async def get_trade_history():
            """Get trade history."""
            try:
                portfolio = self.trading_engine.get_portfolio_status()
                return portfolio.get('recent_trades', [])
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.get("/risk/metrics")
        async def get_risk_metrics():
            """Get risk management metrics."""
            try:
                return self.trading_engine.risk_manager.get_risk_metrics()
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
                
        @self.app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            """WebSocket endpoint for real-time updates."""
            await websocket.accept()
            self.websocket_connections.append(websocket)
            
            try:
                while True:
                    # Send real-time updates
                    update_data = {
                        "type": "update",
                        "timestamp": str(asyncio.get_event_loop().time()),
                        "portfolio": self.trading_engine.get_portfolio_status(),
                        "prices": {
                            symbol: self.data_manager.get_latest_price(symbol)
                            for symbol in self.config.get_trading_pairs()
                        }
                    }
                    
                    await websocket.send_text(json.dumps(update_data))
                    await asyncio.sleep(1)  # Update every second
                    
            except Exception as e:
                self.logger.error(f"WebSocket error: {e}")
            finally:
                if websocket in self.websocket_connections:
                    self.websocket_connections.remove(websocket)
                    
    async def start(self) -> None:
        """Start the API server."""
        try:
            port = self.config.get('api.port', 8000)
            self.logger.info(f"Starting API server on port {port}")
            
            config = uvicorn.Config(
                app=self.app,
                host="0.0.0.0",
                port=port,
                log_level="info"
            )
            
            server = uvicorn.Server(config)
            await server.serve()
            
        except Exception as e:
            self.logger.error(f"Failed to start API server: {e}")
            raise
            
    async def shutdown(self) -> None:
        """Shutdown API server."""
        self.logger.info("Shutting down API server...")
        
        # Close WebSocket connections
        for websocket in self.websocket_connections:
            try:
                await websocket.close()
            except:
                pass
                
        self.logger.info("API server shutdown complete")
