#!/usr/bin/env python3
"""
Real-Time Crypto Trading System with AI-Powered Stacking Ensemble

Main entry point for the trading system that orchestrates all components.
"""

import asyncio
import logging
import signal
import sys
from pathlib import Path
from typing import Optional

from src.utils.config import Config
from src.utils.logger import setup_logger
from src.data.data_manager import DataManager
from src.ensemble.ensemble_manager import EnsembleManager
from src.trading.trading_engine import TradingEngine
from src.dashboard.dashboard_app import DashboardApp
from src.api.api_server import APIServer


class CryptoTradingSystem:
    """Main trading system orchestrator."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the trading system."""
        self.config = Config(config_path)
        self.logger = setup_logger(self.config)
        self.running = False
        
        # Core components
        self.data_manager: Optional[DataManager] = None
        self.ensemble_manager: Optional[EnsembleManager] = None
        self.trading_engine: Optional[TradingEngine] = None
        self.dashboard_app: Optional[DashboardApp] = None
        self.api_server: Optional[APIServer] = None
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    async def initialize(self) -> None:
        """Initialize all system components."""
        try:
            self.logger.info("Initializing Crypto Trading System...")
            
            # Initialize data manager
            self.data_manager = DataManager(self.config)
            await self.data_manager.initialize()
            
            # Initialize ensemble manager
            self.ensemble_manager = EnsembleManager(self.config)
            await self.ensemble_manager.initialize()
            
            # Initialize trading engine
            self.trading_engine = TradingEngine(
                self.config, 
                self.data_manager, 
                self.ensemble_manager
            )
            await self.trading_engine.initialize()
            
            # Initialize API server
            self.api_server = APIServer(
                self.config,
                self.data_manager,
                self.ensemble_manager,
                self.trading_engine
            )
            
            # Initialize dashboard (runs in separate process)
            self.dashboard_app = DashboardApp(self.config)
            
            self.logger.info("System initialization completed successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize system: {e}")
            raise
            
    async def start(self) -> None:
        """Start the trading system."""
        try:
            self.logger.info("Starting Crypto Trading System...")
            self.running = True
            
            # Start all components concurrently
            tasks = [
                asyncio.create_task(self.data_manager.start(), name="data_manager"),
                asyncio.create_task(self.ensemble_manager.start(), name="ensemble_manager"),
                asyncio.create_task(self.trading_engine.start(), name="trading_engine"),
                asyncio.create_task(self.api_server.start(), name="api_server"),
                asyncio.create_task(self.dashboard_app.start(), name="dashboard"),
            ]
            
            self.logger.info("All components started successfully")
            self.logger.info(f"Dashboard: http://localhost:{self.config.get('dashboard.port', 8501)}")
            self.logger.info(f"API Server: http://localhost:{self.config.get('api.port', 8000)}")
            
            # Wait for all tasks to complete or for shutdown signal
            await asyncio.gather(*tasks)
            
        except Exception as e:
            self.logger.error(f"Error during system operation: {e}")
            await self.shutdown()
            
    async def shutdown(self) -> None:
        """Gracefully shutdown the trading system."""
        if not self.running:
            return
            
        self.logger.info("Shutting down Crypto Trading System...")
        self.running = False
        
        # Shutdown components in reverse order
        shutdown_tasks = []
        
        if self.dashboard_app:
            shutdown_tasks.append(self.dashboard_app.shutdown())
            
        if self.api_server:
            shutdown_tasks.append(self.api_server.shutdown())
            
        if self.trading_engine:
            shutdown_tasks.append(self.trading_engine.shutdown())
            
        if self.ensemble_manager:
            shutdown_tasks.append(self.ensemble_manager.shutdown())
            
        if self.data_manager:
            shutdown_tasks.append(self.data_manager.shutdown())
            
        # Wait for all components to shutdown
        if shutdown_tasks:
            await asyncio.gather(*shutdown_tasks, return_exceptions=True)
            
        self.logger.info("System shutdown completed")
        
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.info(f"Received signal {signum}, initiating shutdown...")
        if self.running:
            asyncio.create_task(self.shutdown())


async def main():
    """Main entry point."""
    # Setup basic logging for startup
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    system = None
    try:
        # Create and initialize the trading system
        system = CryptoTradingSystem()
        await system.initialize()
        
        # Start the system
        await system.start()
        
    except KeyboardInterrupt:
        logging.info("Received keyboard interrupt")
    except Exception as e:
        logging.error(f"System error: {e}")
        sys.exit(1)
    finally:
        if system:
            await system.shutdown()


if __name__ == "__main__":
    # Check Python version
    if sys.version_info < (3, 8):
        print("Python 3.8 or higher is required")
        sys.exit(1)
        
    # Ensure required directories exist
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/models").mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    
    # Run the system
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutdown complete")
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)
