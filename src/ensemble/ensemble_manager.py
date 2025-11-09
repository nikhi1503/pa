"""
Stacking Ensemble Manager for combining multiple ML models.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from concurrent.futures import ThreadPoolExecutor

from ..utils.config import Config
from ..models.base_model import BaseModel
from ..models.lstm_model import LSTMModel
from ..models.random_forest_model import RandomForestModel
from ..models.gradient_boosting_models import XGBoostModel, LightGBMModel


class EnsembleManager:
    """Manages the stacking ensemble of ML models."""
    
    def __init__(self, config: Config):
        """Initialize ensemble manager."""
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Model registry
        self.models: Dict[str, BaseModel] = {}
        self.meta_model = None
        
        # Ensemble configuration
        self.ensemble_weights = config.get('ensemble.ensemble_weights', 'auto')
        self.meta_model_type = config.get('ensemble.meta_model', 'xgboost')
        self.cv_folds = config.get('ensemble.cross_validation_folds', 5)
        self.prediction_threshold = config.get('ensemble.prediction_threshold', 0.6)
        
        # Training control
        self.retrain_interval = config.get('model.retrain_interval', 24)  # hours
        self.last_training_time = None
        self.is_training = False
        
        # Threading
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    async def initialize(self) -> None:
        """Initialize ensemble and load models."""
        try:
            self.logger.info("Initializing Ensemble Manager...")
            
            # Initialize individual models
            await self._initialize_models()
            
            # Initialize meta-model
            self._initialize_meta_model()
            
            # Try to load existing models
            await self._load_models()
            
            self.logger.info("Ensemble Manager initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Ensemble Manager: {e}")
            raise
            
    async def _initialize_models(self) -> None:
        """Initialize all individual models."""
        model_configs = self.config.get('models', {})
        
        for model_name, model_config in model_configs.items():
            if not model_config.get('enabled', True):
                continue
                
            try:
                if model_name == 'lstm':
                    self.models[model_name] = LSTMModel(model_config)
                elif model_name == 'random_forest':
                    self.models[model_name] = RandomForestModel(model_config)
                elif model_name == 'xgboost':
                    self.models[model_name] = XGBoostModel(model_config)
                elif model_name == 'lightgbm':
                    self.models[model_name] = LightGBMModel(model_config)
                else:
                    self.logger.warning(f"Unknown model type: {model_name}")
                    continue
                    
                self.logger.info(f"Initialized {model_name} model")
                
            except Exception as e:
                self.logger.error(f"Failed to initialize {model_name} model: {e}")
                
    def _initialize_meta_model(self) -> None:
        """Initialize meta-learner for ensemble."""
        if self.meta_model_type == 'random_forest':
            self.meta_model = RandomForestRegressor(
                n_estimators=50,
                max_depth=10,
                random_state=42
            )
        elif self.meta_model_type == 'xgboost':
            try:
                import xgboost as xgb
                self.meta_model = xgb.XGBRegressor(
                    n_estimators=50,
                    max_depth=4,
                    learning_rate=0.1,
                    random_state=42
                )
            except ImportError:
                self.logger.warning("XGBoost not available, using Random Forest for meta-model")
                self.meta_model = RandomForestRegressor(
                    n_estimators=50,
                    max_depth=10,
                    random_state=42
                )
        else:
            # Default to Random Forest
            self.meta_model = RandomForestRegressor(
                n_estimators=50,
                max_depth=10,
                random_state=42
            )
            
    async def _load_models(self) -> None:
        """Load pre-trained models from disk."""
        model_path = "data/models"
        
        for model_name, model in self.models.items():
            try:
                success = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    model.load_model,
                    model_path
                )
                
                if success:
                    self.logger.info(f"Loaded {model_name} model from disk")
                else:
                    self.logger.info(f"No saved {model_name} model found")
                    
            except Exception as e:
                self.logger.error(f"Error loading {model_name} model: {e}")
                
    async def train_ensemble(self, data: pd.DataFrame, retrain: bool = False) -> Dict[str, Any]:
        """Train the entire ensemble."""
        if self.is_training and not retrain:
            self.logger.info("Training already in progress")
            return {'status': 'training_in_progress'}
            
        self.is_training = True
        training_results = {}
        
        try:
            self.logger.info("Starting ensemble training...")
            
            # Prepare data
            X, y = self._prepare_training_data(data)
            
            if len(X) < 100:
                raise ValueError("Insufficient data for training")
                
            # Train individual models
            model_predictions = await self._train_individual_models(X, y)
            
            # Train meta-model
            meta_results = await self._train_meta_model(model_predictions, y)
            
            # Save models
            await self._save_models()
            
            # Update training time
            self.last_training_time = datetime.now()
            
            training_results = {
                'status': 'completed',
                'training_time': datetime.now().isoformat(),
                'models_trained': len(self.models),
                'meta_model_score': meta_results.get('score', 0.0),
                'individual_scores': {name: model.validation_score 
                                    for name, model in self.models.items() if model.is_trained}
            }
            
            self.logger.info(f"Ensemble training completed successfully")
            
        except Exception as e:
            self.logger.error(f"Ensemble training failed: {e}")
            training_results = {
                'status': 'failed',
                'error': str(e)
            }
        finally:
            self.is_training = False
            
        return training_results
        
    def _prepare_training_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for training."""
        # Remove NaN values
        data_clean = data.dropna()
        
        if len(data_clean) < 10:
            raise ValueError("Insufficient clean data for training")
            
        # Define feature columns
        feature_columns = [col for col in data_clean.columns 
                         if col not in ['timestamp', 'price_change_1h']]
        
        # Extract features and target
        X = data_clean[feature_columns].values
        y = data_clean['price_change_1h'].values
        
        return X, y
        
    async def _train_individual_models(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Train all individual models and collect predictions."""
        model_predictions = []
        
        # Train models concurrently
        training_tasks = []
        for model_name, model in self.models.items():
            if hasattr(model, 'feature_columns'):
                model.feature_columns = [f"feature_{i}" for i in range(X.shape[1])]
            
            task = asyncio.get_event_loop().run_in_executor(
                self.executor,
                self._train_single_model,
                model, X, y
            )
            training_tasks.append((model_name, task))
            
        # Wait for all training to complete
        for model_name, task in training_tasks:
            try:
                predictions = await task
                if predictions is not None:
                    model_predictions.append(predictions)
                    self.logger.info(f"{model_name} training completed")
            except Exception as e:
                self.logger.error(f"Training failed for {model_name}: {e}")
                
        if not model_predictions:
            raise ValueError("No models trained successfully")
            
        # Stack predictions
        return np.column_stack(model_predictions)
        
    def _train_single_model(self, model: BaseModel, X: np.ndarray, y: np.ndarray) -> Optional[np.ndarray]:
        """Train a single model and return cross-validation predictions."""
        try:
            # Train the model
            model.train(X, y)
            
            # Generate cross-validation predictions for meta-model training
            from sklearn.model_selection import cross_val_predict
            
            if hasattr(model, 'model') and model.model is not None:
                cv_predictions = cross_val_predict(
                    model.model, X, y, cv=self.cv_folds
                )
                return cv_predictions
            else:
                return None
                
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            return None
            
    async def _train_meta_model(self, predictions: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the meta-learner."""
        try:
            self.logger.info("Training meta-model...")
            
            # Train meta-model
            self.meta_model.fit(predictions, y)
            
            # Calculate cross-validation score
            cv_score = cross_val_score(
                self.meta_model, predictions, y, 
                cv=self.cv_folds, scoring='r2'
            ).mean()
            
            self.logger.info(f"Meta-model training completed - CV Score: {cv_score:.4f}")
            
            return {'score': cv_score}
            
        except Exception as e:
            self.logger.error(f"Meta-model training failed: {e}")
            return {'score': 0.0}
            
    async def _save_models(self) -> None:
        """Save all trained models."""
        model_path = "data/models"
        
        save_tasks = []
        for model_name, model in self.models.items():
            if model.is_trained:
                task = asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    model.save_model,
                    model_path
                )
                save_tasks.append(task)
                
        if save_tasks:
            await asyncio.gather(*save_tasks, return_exceptions=True)
            
        # Save meta-model
        try:
            import joblib
            joblib.dump(self.meta_model, f"{model_path}/meta_model.pkl")
        except Exception as e:
            self.logger.error(f"Failed to save meta-model: {e}")
            
    async def predict(self, X: np.ndarray) -> Dict[str, Any]:
        """Make ensemble prediction."""
        try:
            # Collect predictions from all models
            individual_predictions = {}
            model_predictions = []
            
            for model_name, model in self.models.items():
                if model.is_trained:
                    try:
                        pred = model.predict(X)
                        if len(pred) > 0:
                            individual_predictions[model_name] = pred[-1]  # Latest prediction
                            model_predictions.append(pred)
                    except Exception as e:
                        self.logger.error(f"Prediction failed for {model_name}: {e}")
                        
            if not model_predictions:
                return {
                    'ensemble_prediction': 0.0,
                    'confidence': 0.0,
                    'individual_predictions': {},
                    'status': 'no_trained_models'
                }
                
            # Stack predictions for meta-model
            stacked_predictions = np.column_stack([pred[-1:] for pred in model_predictions])
            
            # Meta-model prediction
            if self.meta_model is not None:
                ensemble_pred = self.meta_model.predict(stacked_predictions)[0]
            else:
                # Simple average if no meta-model
                ensemble_pred = np.mean([pred[-1] for pred in model_predictions])
                
            # Calculate confidence (inverse of prediction variance)
            pred_values = list(individual_predictions.values())
            confidence = 1.0 / (1.0 + np.std(pred_values)) if len(pred_values) > 1 else 0.5
            
            return {
                'ensemble_prediction': float(ensemble_pred),
                'confidence': float(confidence),
                'individual_predictions': individual_predictions,
                'model_count': len(individual_predictions),
                'status': 'success'
            }
            
        except Exception as e:
            self.logger.error(f"Ensemble prediction failed: {e}")
            return {
                'ensemble_prediction': 0.0,
                'confidence': 0.0,
                'individual_predictions': {},
                'status': 'error',
                'error': str(e)
            }
            
    async def start(self) -> None:
        """Start the ensemble manager."""
        self.logger.info("Starting Ensemble Manager...")
        
        # Start periodic retraining
        while True:
            try:
                # Check if retraining is needed
                if self._should_retrain():
                    self.logger.info("Triggering periodic retraining")
                    # In a real system, you'd get fresh data here
                    # For now, we'll skip automatic retraining
                    pass
                    
                await asyncio.sleep(3600)  # Check every hour
                
            except Exception as e:
                self.logger.error(f"Error in ensemble manager loop: {e}")
                await asyncio.sleep(300)  # Wait 5 minutes on error
                
    def _should_retrain(self) -> bool:
        """Check if models should be retrained."""
        if self.last_training_time is None:
            return True
            
        time_since_training = datetime.now() - self.last_training_time
        return time_since_training > timedelta(hours=self.retrain_interval)
        
    def get_model_status(self) -> Dict[str, Any]:
        """Get status of all models in the ensemble."""
        status = {
            'meta_model_trained': self.meta_model is not None,
            'last_training_time': self.last_training_time.isoformat() if self.last_training_time else None,
            'is_training': self.is_training,
            'models': {}
        }
        
        for model_name, model in self.models.items():
            status['models'][model_name] = model.get_model_info()
            
        return status
        
    async def shutdown(self) -> None:
        """Shutdown ensemble manager."""
        self.logger.info("Shutting down Ensemble Manager...")
        self.executor.shutdown(wait=True)
        self.logger.info("Ensemble Manager shutdown complete")
