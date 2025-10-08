import xgboost as xgb
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class XGBoostModel:
    """XGBoost model wrapper for federated learning."""
    
    def __init__(self, params=None, num_boost_round=100):
        """
        Initialize XGBoost model.
        
        Args:
            params: XGBoost parameters dict
            num_boost_round: Number of boosting rounds
        """
        if params is None:
            # Default params optimized for binary classification with imbalance
            self.params = {
                'objective': 'binary:logistic',
                'eval_metric': ['auc', 'logloss'],
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_weight': 1,
                'gamma': 0.1,
                'reg_alpha': 0.1,  # L1 regularization
                'reg_lambda': 1.0,  # L2 regularization
                'seed': 42,
                'tree_method': 'hist',  # Fast histogram-based method
            }
        else:
            self.params = params
        
        self.num_boost_round = num_boost_round
        self.model = None
    
    def set_scale_pos_weight(self, ratio):
        """
        Set scale_pos_weight to handle class imbalance.
        
        Args:
            ratio: negative_samples / positive_samples
        """
        self.params['scale_pos_weight'] = ratio
        print(f"✅ Set scale_pos_weight = {ratio:.2f}")
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features (numpy array)
            y_train: Training labels (numpy array)
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            verbose: Whether to print training progress
        """
        dtrain = xgb.DMatrix(X_train, label=y_train)
        
        evals = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            evals.append((dval, 'val'))
        
        # Train model
        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
            evals=evals,
            verbose_eval=verbose
        )
        
        return self.model
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        dmatrix = xgb.DMatrix(X)
        return self.model.predict(dmatrix)
    
    def predict(self, X, threshold=0.5):
        """Get binary predictions."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)
    
    def evaluate(self, X, y, threshold=0.5):
        """
        Evaluate model and return metrics.
        
        Args:
            X: Features
            y: True labels
            threshold: Decision threshold
            
        Returns:
            dict: Dictionary of metrics
        """
        probs = self.predict_proba(X)
        preds = (probs >= threshold).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y, preds),
            'precision': precision_score(y, preds, zero_division=0),
            'recall': recall_score(y, preds, zero_division=0),
            'f1': f1_score(y, preds, zero_division=0),
        }
        
        try:
            metrics['auc'] = roc_auc_score(y, probs)
        except ValueError:
            metrics['auc'] = 0.0
        
        return metrics
    
    def get_params(self):
        """Get model parameters (booster weights) as numpy array."""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Get booster as byte array
        booster_bytes = self.model.save_raw(raw_format='ubj')
        return np.frombuffer(booster_bytes, dtype=np.uint8)
    
    def set_params(self, params_array):
        """Set model parameters from numpy array."""
        # Convert numpy array back to bytes and load
        booster_bytes = params_array.tobytes()
        self.model = xgb.Booster()
        self.model.load_model(bytearray(booster_bytes))
    
    def get_feature_importance(self, importance_type='gain'):
        """
        Get feature importance.
        
        Args:
            importance_type: 'gain', 'weight', or 'cover'
            
        Returns:
            dict: Feature importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        return self.model.get_score(importance_type=importance_type)
    
    def save(self, filepath):
        """Save model to file."""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        self.model.save_model(filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load(self, filepath):
        """Load model from file."""
        self.model = xgb.Booster()
        self.model.load_model(filepath)
        print(f"✅ Model loaded from {filepath}")