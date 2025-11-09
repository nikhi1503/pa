"""
Random Forest model for cryptocurrency price prediction.
"""

from datetime import datetime
from typing import Dict, Any
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from .base_model import BaseModel


class RandomForestModel(BaseModel):
    """Random Forest model for price prediction."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Random Forest model."""
        super().__init__("random_forest", config)
        
        # Random Forest parameters
        self.n_estimators = config.get('n_estimators', 100)
        self.max_depth = config.get('max_depth', 20)
        self.min_samples_split = config.get('min_samples_split', 5)
        self.min_samples_leaf = config.get('min_samples_leaf', 2)
        self.max_features = config.get('max_features', 'sqrt')
        self.random_state = config.get('random_state', 42)
        
    def build_model(self) -> RandomForestRegressor:
        """Build Random Forest model."""
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1
        )
        
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the Random Forest model."""
        try:
            self.logger.info("Training Random Forest model...")
            
            # Build model
            self.model = self.build_model()
            
            # Train model
            self.model.fit(X, y)
            
            # Calculate training score
            self.training_score = self.model.score(X, y)
            
            # Cross-validation score
            cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='r2')
            self.validation_score = np.mean(cv_scores)
            
            self.is_trained = True
            self.last_trained = datetime.now()
            
            self.logger.info(f"Random Forest training completed - Training: {self.training_score:.4f}, "
                           f"CV: {self.validation_score:.4f}")
            
            return {
                'training_score': self.training_score,
                'validation_score': self.validation_score,
                'cv_std': np.std(cv_scores)
            }
            
        except Exception as e:
            self.logger.error(f"Random Forest training failed: {e}")
            raise
            
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with Random Forest model."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
            
        return self.model.predict(X)
        
    def predict_with_confidence(self, X: np.ndarray) -> tuple:
        """Make predictions with confidence intervals."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
            
        # Get predictions from all trees
        tree_predictions = np.array([tree.predict(X) for tree in self.model.estimators_])
        
        # Calculate mean and standard deviation
        mean_predictions = np.mean(tree_predictions, axis=0)
        std_predictions = np.std(tree_predictions, axis=0)
        
        # Calculate confidence intervals (95%)
        confidence_lower = mean_predictions - 1.96 * std_predictions
        confidence_upper = mean_predictions + 1.96 * std_predictions
        
        return mean_predictions, confidence_lower, confidence_upper
