"""
XGBoost model for cryptocurrency price prediction.
"""

from datetime import datetime
from typing import Dict, Any
import numpy as np
import xgboost as xgb
from sklearn.model_selection import cross_val_score
from .base_model import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost model for price prediction."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize XGBoost model."""
        super().__init__("xgboost", config)
        
        # XGBoost parameters
        self.n_estimators = config.get('n_estimators', 100)
        self.max_depth = config.get('max_depth', 6)
        self.learning_rate = config.get('learning_rate', 0.1)
        self.subsample = config.get('subsample', 0.8)
        self.colsample_bytree = config.get('colsample_bytree', 0.8)
        self.random_state = config.get('random_state', 42)
        
    def build_model(self) -> xgb.XGBRegressor:
        """Build XGBoost model."""
        return xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=0
        )
        
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the XGBoost model."""
        try:
            self.logger.info("Training XGBoost model...")
            
            # Build model
            self.model = self.build_model()
            
            # Split data for validation
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Train model with early stopping
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=20,
                verbose=False
            )
            
            # Calculate scores
            self.training_score = self.model.score(X_train, y_train)
            self.validation_score = self.model.score(X_val, y_val)
            
            self.is_trained = True
            self.last_trained = datetime.now()
            
            self.logger.info(f"XGBoost training completed - Training: {self.training_score:.4f}, "
                           f"Validation: {self.validation_score:.4f}")
            
            return {
                'training_score': self.training_score,
                'validation_score': self.validation_score,
                'best_iteration': self.model.best_iteration
            }
            
        except Exception as e:
            self.logger.error(f"XGBoost training failed: {e}")
            raise
            
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with XGBoost model."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
            
        return self.model.predict(X)


class LightGBMModel(BaseModel):
    """LightGBM model for price prediction."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize LightGBM model."""
        super().__init__("lightgbm", config)
        
        # LightGBM parameters
        self.n_estimators = config.get('n_estimators', 100)
        self.max_depth = config.get('max_depth', -1)
        self.learning_rate = config.get('learning_rate', 0.1)
        self.num_leaves = config.get('num_leaves', 31)
        self.subsample = config.get('subsample', 0.8)
        self.colsample_bytree = config.get('colsample_bytree', 0.8)
        self.random_state = config.get('random_state', 42)
        
    def build_model(self):
        """Build LightGBM model."""
        try:
            import lightgbm as lgb
            return lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=-1
            )
        except ImportError:
            raise ImportError("LightGBM is required for this model")
        
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the LightGBM model."""
        try:
            self.logger.info("Training LightGBM model...")
            
            # Build model
            self.model = self.build_model()
            
            # Split data for validation
            split_idx = int(len(X) * 0.8)
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Train model with early stopping
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    self.model.__class__.__module__.split('.')[0] + '.early_stopping(20)'
                ] if hasattr(self.model, 'callbacks') else None
            )
            
            # Calculate scores
            self.training_score = self.model.score(X_train, y_train)
            self.validation_score = self.model.score(X_val, y_val)
            
            self.is_trained = True
            self.last_trained = datetime.now()
            
            self.logger.info(f"LightGBM training completed - Training: {self.training_score:.4f}, "
                           f"Validation: {self.validation_score:.4f}")
            
            return {
                'training_score': self.training_score,
                'validation_score': self.validation_score
            }
            
        except Exception as e:
            self.logger.error(f"LightGBM training failed: {e}")
            raise
            
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with LightGBM model."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
            
        return self.model.predict(X)
