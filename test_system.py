"""
Example script to test the trading system components.
"""

import asyncio
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.utils.config import Config
from src.utils.logger import setup_logger
from src.data.data_manager import DataManager


async def test_data_manager():
    """Test data manager functionality."""
    config = Config()
    logger = setup_logger(config)
    
    print("Testing Data Manager...")
    
    data_manager = DataManager(config)
    
    try:
        await data_manager.initialize()
        print("✅ Data Manager initialized successfully")
        
        # Test data fetching
        pairs = config.get_trading_pairs()
        if pairs:
            symbol = pairs[0]
            print(f"Testing with symbol: {symbol}")
            
            # Get historical data
            historical_data = data_manager.get_historical_data(symbol)
            if not historical_data.empty:
                print(f"✅ Historical data: {len(historical_data)} rows")
                print(f"Columns: {list(historical_data.columns)}")
            else:
                print("⚠️  No historical data available")
                
            # Get features
            features = data_manager.get_features_for_prediction(symbol)
            if len(features) > 0:
                print(f"✅ Features: {features.shape}")
            else:
                print("⚠️  No features available")
        
    except Exception as e:
        print(f"❌ Error testing Data Manager: {e}")
    finally:
        await data_manager.shutdown()


async def test_config():
    """Test configuration system."""
    print("Testing Configuration...")
    
    try:
        config = Config()
        print("✅ Config loaded successfully")
        
        # Test basic configuration
        print(f"Paper Trading: {config.is_paper_trading()}")
        print(f"Trading Pairs: {config.get_trading_pairs()}")
        print(f"Log Level: {config.get('general.log_level', 'INFO')}")
        
        # Test exchange config
        exchanges = config.get('exchanges', {})
        print(f"Configured Exchanges: {list(exchanges.keys())}")
        
        # Test model config
        models = config.get('models', {})
        enabled_models = [name for name, cfg in models.items() if cfg.get('enabled', True)]
        print(f"Enabled Models: {enabled_models}")
        
    except Exception as e:
        print(f"❌ Error testing Config: {e}")


def test_logger():
    """Test logging system."""
    print("Testing Logger...")
    
    try:
        config = Config()
        logger = setup_logger(config)
        
        # Test different log levels
        logger.info("✅ Logger test - INFO level")
        logger.warning("⚠️  Logger test - WARNING level")
        logger.error("❌ Logger test - ERROR level")
        
        print("✅ Logger working correctly")
        
    except Exception as e:
        print(f"❌ Error testing Logger: {e}")


async def main():
    """Run all tests."""
    print("🚀 Testing Crypto Trading System Components\n")
    
    # Test configuration
    test_config()
    print()
    
    # Test logging
    test_logger()
    print()
    
    # Test data manager
    await test_data_manager()
    print()
    
    print("✅ All tests completed!")


if __name__ == "__main__":
    # Run tests
    asyncio.run(main())
