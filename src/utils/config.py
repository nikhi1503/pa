"""
Configuration management for the crypto trading system.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml
from dotenv import load_dotenv


class Config:
    """Configuration manager that handles YAML config and environment variables."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize configuration."""
        self.config_path = Path(config_path)
        self._config_data: Dict[str, Any] = {}
        
        # Load environment variables
        load_dotenv()
        
        # Load configuration
        self._load_config()
        
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    self._config_data = yaml.safe_load(f) or {}
            else:
                raise FileNotFoundError(f"Config file not found: {self.config_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load configuration: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'database.host')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        # Check environment variable first (convert dots to underscores, uppercase)
        env_key = key.upper().replace('.', '_')
        env_value = os.getenv(env_key)
        
        if env_value is not None:
            # Try to convert to appropriate type
            return self._convert_env_value(env_value)
        
        # Navigate through nested dictionary
        keys = key.split('.')
        value = self._config_data
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def _convert_env_value(self, value: str) -> Union[str, int, float, bool]:
        """Convert environment variable string to appropriate type."""
        # Boolean conversion
        if value.lower() in ('true', 'false'):
            return value.lower() == 'true'
        
        # Numeric conversion
        try:
            if '.' in value:
                return float(value)
            else:
                return int(value)
        except ValueError:
            pass
        
        # List conversion (comma-separated)
        if ',' in value:
            return [item.strip() for item in value.split(',')]
        
        return value
    
    def get_exchange_config(self, exchange_name: str) -> Dict[str, Any]:
        """Get exchange-specific configuration."""
        exchange_config = self.get(f'exchanges.{exchange_name}', {})
        
        # Add API credentials from environment
        api_key_var = f"{exchange_name.upper()}_API_KEY"
        secret_var = f"{exchange_name.upper()}_SECRET_KEY"
        passphrase_var = f"{exchange_name.upper()}_PASSPHRASE"
        
        exchange_config.update({
            'api_key': os.getenv(api_key_var),
            'secret': os.getenv(secret_var),
            'passphrase': os.getenv(passphrase_var),
        })
        
        return exchange_config
    
    def get_database_url(self) -> str:
        """Get database URL from environment or config."""
        return os.getenv('DATABASE_URL') or self.get('database.url')
    
    def get_redis_url(self) -> str:
        """Get Redis URL from environment or config."""
        return os.getenv('REDIS_URL') or self.get('redis.url', 'redis://localhost:6379')
    
    def is_paper_trading(self) -> bool:
        """Check if paper trading mode is enabled."""
        return self.get('general.paper_trading', True)
    
    def get_trading_pairs(self) -> list:
        """Get list of trading pairs."""
        env_pairs = os.getenv('TRADING_PAIRS')
        if env_pairs:
            return [pair.strip() for pair in env_pairs.split(',')]
        return self.get('trading.trading_pairs', [])
    
    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return self.get(f'models.{model_name}', {})
    
    def get_risk_config(self) -> Dict[str, Any]:
        """Get risk management configuration."""
        return self.get('trading.risk_management', {})
    
    def update(self, key: str, value: Any) -> None:
        """Update configuration value."""
        keys = key.split('.')
        config = self._config_data
        
        # Navigate to parent dictionary
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def save(self) -> None:
        """Save configuration back to file."""
        try:
            with open(self.config_path, 'w') as f:
                yaml.dump(self._config_data, f, default_flow_style=False, indent=2)
        except Exception as e:
            raise RuntimeError(f"Failed to save configuration: {e}")
    
    def reload(self) -> None:
        """Reload configuration from file."""
        self._load_config()
    
    def to_dict(self) -> Dict[str, Any]:
        """Return configuration as dictionary."""
        return self._config_data.copy()
