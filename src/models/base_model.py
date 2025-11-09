"""
Base class for machine learning models in the trading system.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import joblib
import logging
from pathlib import Path


class BaseModel(ABC):
    """Base class for all trading ML models."""
    
    def __init__(self, name: str, config: Dict[str, Any]):
        """Initialize base model."""
        self.name = name
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.{name}")
        
        # Model state
        self.model = None
        self.is_trained = False
        self.feature_columns = []
        self.target_column = 'price_change_1h'
        
        # Performance metrics
        self.training_score = 0.0
        self.validation_score = 0.0
        self.last_trained = None
        
    @abstractmethod
    def build_model(self) -> Any:
        """Build the ML model architecture."""
        pass
        
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the model."""
        pass
        
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        pass
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for training/prediction."""
        # Remove rows with NaN values
        df = df.dropna()
        
        if len(df) < 10:
            raise ValueError("Insufficient data for model training")
            
        # Define feature columns if not set
        if not self.feature_columns:
            self.feature_columns = [col for col in df.columns 
                                  if col not in ['timestamp', self.target_column]]
        
        # Extract features and target
        X = df[self.feature_columns].values
        y = df[self.target_column].values if self.target_column in df.columns else None
        
        return X, y
        
    def validate_model(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Validate model performance."""
        if not self.is_trained:
            return 0.0
            
        predictions = self.predict(X_val)
        
        # Calculate R² score
        ss_res = np.sum((y_val - predictions) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2_score = 1 - (ss_res / (ss_tot + 1e-8))
        
        return r2_score
        
    def save_model(self, path: str) -> None:
        """Save model to disk."""
        try:
            model_path = Path(path) / f"{self.name}_model.pkl"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            model_data = {
                'model': self.model,
                'feature_columns': self.feature_columns,
                'config': self.config,
                'is_trained': self.is_trained,
                'training_score': self.training_score,
                'validation_score': self.validation_score,
                'last_trained': self.last_trained
            }
            
            joblib.dump(model_data, model_path)
            self.logger.info(f"Model saved to {model_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            
    def load_model(self, path: str) -> bool:
        """Load model from disk."""
        try:
            model_path = Path(path) / f"{self.name}_model.pkl"
            
            if not model_path.exists():
                self.logger.warning(f"Model file not found: {model_path}")
                return False
                
            model_data = joblib.load(model_path)
            
            self.model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            self.is_trained = model_data['is_trained']
            self.training_score = model_data.get('training_score', 0.0)
            self.validation_score = model_data.get('validation_score', 0.0)
            self.last_trained = model_data.get('last_trained')
            
            self.logger.info(f"Model loaded from {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
            
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance scores."""
        if not hasattr(self.model, 'feature_importances_'):
            return None
            
        importance_dict = {}
        for i, col in enumerate(self.feature_columns):
            importance_dict[col] = float(self.model.feature_importances_[i])
            
        return importance_dict
        
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'name': self.name,
            'is_trained': self.is_trained,
            'training_score': self.training_score,
            'validation_score': self.validation_score,
            'last_trained': self.last_trained,
            'feature_count': len(self.feature_columns),
            'config': self.config
        }
