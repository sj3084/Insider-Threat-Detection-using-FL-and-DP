import argparse
import numpy as np
import flwr as fl
from sklearn.metrics import log_loss
from utils import load_client_data
from model_xgboost import XGBoostModel

class XGBoostClient(fl.client.NumPyClient):
    """Flower client for XGBoost model."""
    
    def __init__(self, X_train, y_train, X_test, y_test, xgb_params=None, num_boost_round=50):
        """
        Initialize XGBoost client.
        
        Args:
            X_train: Training features (numpy array)
            y_train: Training labels (numpy array)
            X_test: Test features (numpy array)
            y_test: Test labels (numpy array)
            xgb_params: XGBoost parameters
            num_boost_round: Number of boosting rounds per fit
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.num_boost_round = num_boost_round
        
        # Initialize model
        self.model = XGBoostModel(params=xgb_params, num_boost_round=num_boost_round)
        
        # Calculate and set class imbalance ratio
        neg_count = np.sum(y_train == 0)
        pos_count = np.sum(y_train == 1)
        
        if pos_count > 0:
            scale_pos_weight = neg_count / pos_count
            self.model.set_scale_pos_weight(scale_pos_weight)
            print(f"📊 Class distribution: Benign={neg_count}, Malicious={pos_count}")
        else:
            print("⚠️ Warning: No positive samples in training data!")
    
    def get_parameters(self, config=None):
        """Return model parameters."""
        if self.model.model is None:
            # Return empty array if model not trained yet
            return [np.array([])]
        return [self.model.get_params()]
    
    def set_parameters(self, parameters):
        """Set model parameters."""
        if len(parameters) > 0 and len(parameters[0]) > 0:
            self.model.set_params(parameters[0])
    
    def fit(self, parameters, config):
        """Train model locally."""
        # Set global model parameters (if available)
        self.set_parameters(parameters)
        
        # Get training config
        local_epochs = int(config.get("local_epochs", 1))
        
        # For XGBoost, we train for num_boost_round * local_epochs trees
        actual_rounds = self.num_boost_round * local_epochs
        
        print(f"🔄 Training XGBoost for {actual_rounds} rounds...")
        
        # Train model
        self.model.num_boost_round = actual_rounds
        self.model.train(self.X_train, self.y_train, verbose=False)
        
        # Evaluate on training data
        train_metrics = self.model.evaluate(self.X_train, self.y_train)
        
        # Calculate loss
        train_probs = self.model.predict_proba(self.X_train)
        train_loss = log_loss(self.y_train, train_probs)
        
        print(f"✅ Training complete - Loss: {train_loss:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        
        return (
            self.get_parameters(),
            len(self.X_train),
            {
                "loss": float(train_loss),
                "accuracy": float(train_metrics['accuracy'])
            }
        )
    
    def evaluate(self, parameters, config):
        """Evaluate model on test set."""
        # Set global model parameters
        self.set_parameters(parameters)
        
        # Get predictions
        test_probs = self.model.predict_proba(self.X_test)
        
        # Calculate loss
        test_loss = log_loss(self.y_test, test_probs)
        
        # Calculate metrics
        metrics = self.model.evaluate(self.X_test, self.y_test)
        
        print(f"📊 Evaluation - Loss: {test_loss:.4f}, Acc: {metrics['accuracy']:.4f}, "
              f"Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, "
              f"F1: {metrics['f1']:.4f}, AUC: {metrics['auc']:.4f}")
        
        return float(test_loss), len(self.X_test), metrics

def start_client(csv_path, server_address="127.0.0.1:8080", num_boost_round=50):
    """Start XGBoost federated learning client."""
    print(f"🚀 Starting XGBoost client with data from {csv_path}")
    
    # Load data
    train_ds, test_ds, in_dim = load_client_data(csv_path)
    
    # Convert to numpy arrays
    X_train = np.array([train_ds[i][0].numpy() for i in range(len(train_ds))])
    y_train = np.array([train_ds[i][1].numpy() for i in range(len(train_ds))])
    
    X_test = np.array([test_ds[i][0].numpy() for i in range(len(test_ds))])
    y_test = np.array([test_ds[i][1].numpy() for i in range(len(test_ds))])
    
    print(f"📊 Train: {len(X_train)} samples, Test: {len(X_test)} samples")
    
    # XGBoost parameters
    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': ['auc', 'logloss'],
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 1,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'seed': 42,
        'tree_method': 'hist',
    }
    
    # Create client
    client = XGBoostClient(
        X_train, y_train, 
        X_test, y_test,
        xgb_params=xgb_params,
        num_boost_round=num_boost_round
    )
    
    # Start Flower client
    fl.client.start_numpy_client(server_address=server_address, client=client)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to client data CSV")
    parser.add_argument("--server", default="127.0.0.1:8080", help="Server address")
    parser.add_argument("--num_boost_round", type=int, default=50, help="Boosting rounds per fit")
    
    args = parser.parse_args()
    
    start_client(args.data, args.server, args.num_boost_round)