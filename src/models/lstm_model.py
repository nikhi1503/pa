"""
LSTM Neural Network model for cryptocurrency price prediction.
"""

from datetime import datetime
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

from .base_model import BaseModel


class LSTMModel(BaseModel):
    """LSTM Neural Network for time series prediction."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize LSTM model."""
        super().__init__("lstm", config)
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM model")
            
        # LSTM-specific configuration
        self.sequence_length = config.get('sequence_length', 60)
        self.layers = config.get('layers', [50, 50, 1])
        self.dropout = config.get('dropout', 0.2)
        self.epochs = config.get('epochs', 100)
        self.batch_size = config.get('batch_size', 32)
        self.learning_rate = config.get('learning_rate', 0.001)
        
        # Data preprocessing
        self.scaler_X = None
        self.scaler_y = None
        
    def build_model(self) -> tf.keras.Model:
        """Build LSTM model architecture."""
        model = Sequential()
        
        # First LSTM layer
        if len(self.layers) > 2:
            model.add(LSTM(
                self.layers[0],
                return_sequences=True,
                input_shape=(self.sequence_length, len(self.feature_columns))
            ))
            model.add(Dropout(self.dropout))
            
            # Hidden LSTM layers
            for i in range(1, len(self.layers) - 1):
                return_sequences = i < len(self.layers) - 2
                model.add(LSTM(self.layers[i], return_sequences=return_sequences))
                model.add(Dropout(self.dropout))
        else:
            # Single LSTM layer
            model.add(LSTM(
                self.layers[0],
                input_shape=(self.sequence_length, len(self.feature_columns))
            ))
            model.add(Dropout(self.dropout))
        
        # Output layer
        model.add(Dense(self.layers[-1]))
        
        # Compile model
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )
        
        return model
        
    def prepare_sequences(self, X: np.ndarray, y: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequential data for LSTM."""
        if len(X) < self.sequence_length:
            raise ValueError(f"Insufficient data. Need at least {self.sequence_length} samples")
            
        X_sequences = []
        y_sequences = []
        
        for i in range(self.sequence_length, len(X)):
            X_sequences.append(X[i-self.sequence_length:i])
            if y is not None:
                y_sequences.append(y[i])
                
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences) if y is not None else None
        
        return X_sequences, y_sequences
        
    def scale_data(self, X: np.ndarray, y: np.ndarray = None, fit: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Scale input and output data."""
        from sklearn.preprocessing import MinMaxScaler
        
        if fit or self.scaler_X is None:
            self.scaler_X = MinMaxScaler()
            # Reshape for scaling (flatten sequences)
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_scaled = self.scaler_X.fit_transform(X_reshaped)
            X_scaled = X_scaled.reshape(X.shape)
        else:
            X_reshaped = X.reshape(-1, X.shape[-1])
            X_scaled = self.scaler_X.transform(X_reshaped)
            X_scaled = X_scaled.reshape(X.shape)
            
        y_scaled = None
        if y is not None:
            if fit or self.scaler_y is None:
                self.scaler_y = MinMaxScaler()
                y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
            else:
                y_scaled = self.scaler_y.transform(y.reshape(-1, 1)).flatten()
                
        return X_scaled, y_scaled
        
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the LSTM model."""
        try:
            self.logger.info("Training LSTM model...")
            
            # Prepare sequences
            X_seq, y_seq = self.prepare_sequences(X, y)
            
            # Scale data
            X_scaled, y_scaled = self.scale_data(X_seq, y_seq, fit=True)
            
            # Split data
            split_idx = int(len(X_scaled) * 0.8)
            X_train, X_val = X_scaled[:split_idx], X_scaled[split_idx:]
            y_train, y_val = y_scaled[:split_idx], y_scaled[split_idx:]
            
            # Build model
            self.model = self.build_model()
            
            # Define callbacks
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=20,
                    restore_best_weights=True
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=10,
                    min_lr=1e-6
                )
            ]
            
            # Train model
            history = self.model.fit(
                X_train, y_train,
                batch_size=self.batch_size,
                epochs=self.epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=0
            )
            
            # Calculate scores
            self.training_score = 1.0 - min(history.history['loss'])
            self.validation_score = 1.0 - min(history.history['val_loss'])
            self.is_trained = True
            self.last_trained = datetime.now()
            
            self.logger.info(f"LSTM training completed - Training: {self.training_score:.4f}, "
                           f"Validation: {self.validation_score:.4f}")
            
            return {
                'training_score': self.training_score,
                'validation_score': self.validation_score,
                'epochs_trained': len(history.history['loss'])
            }
            
        except Exception as e:
            self.logger.error(f"LSTM training failed: {e}")
            raise
            
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with LSTM model."""
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
            
        try:
            # Prepare sequences
            X_seq, _ = self.prepare_sequences(X)
            
            # Scale data
            X_scaled, _ = self.scale_data(X_seq, fit=False)
            
            # Make predictions
            predictions_scaled = self.model.predict(X_scaled, verbose=0)
            
            # Inverse scale predictions
            predictions = self.scaler_y.inverse_transform(predictions_scaled).flatten()
            
            return predictions
            
        except Exception as e:
            self.logger.error(f"LSTM prediction failed: {e}")
            return np.array([])
            
    def predict_single(self, X: np.ndarray) -> float:
        """Make single prediction from latest sequence."""
        if len(X) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} samples for prediction")
            
        # Take last sequence
        X_latest = X[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        
        # Scale data
        X_scaled, _ = self.scale_data(X_latest, fit=False)
        
        # Predict
        prediction_scaled = self.model.predict(X_scaled, verbose=0)[0]
        
        # Inverse scale
        prediction = self.scaler_y.inverse_transform([[prediction_scaled]])[0][0]
        
        return prediction
        
    def get_model_summary(self) -> str:
        """Get model architecture summary."""
        if self.model is None:
            return "Model not built"
            
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\n'.join(summary_list)
