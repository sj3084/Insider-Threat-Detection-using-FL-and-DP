import flwr as fl
from utils import load_client_data
from model_xgboost import XGBoostModel
from client_xgboost import XGBoostClient
import numpy as np
import pandas as pd
from server import LoggingFedAvg

class XGBoostFedAvgWithHistory(LoggingFedAvg):
    """Extension of LoggingFedAvg for XGBoost that stores history and model."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = []
        self.global_model_params = None
    
    def aggregate_fit(self, rnd, results, failures):
        """Aggregate model updates from clients."""
        if not results:
            return None
        
        print(f"\n[ROUND {rnd}] Aggregating {len(results)} client updates...")
        
        # Log client metrics
        for cid, fit_res in results:
            metrics = fit_res.metrics or {}
            print(
                f"Client {cid}: {fit_res.num_examples} samples, "
                f"loss: {metrics.get('loss', 0):.4f}, "
                f"accuracy: {metrics.get('accuracy', 0):.4f}"
            )
        
        # Aggregate parameters using FedAvg
        aggregated = super().aggregate_fit(rnd, results, failures)
        
        if aggregated is not None:
            self.global_model_params = aggregated[0]
        
        return aggregated
    
    def aggregate_evaluate(self, rnd, results, failures):
        """Aggregate evaluation metrics from clients."""
        if not results:
            return None
        
        print(f"\n[ROUND {rnd}] Aggregating evaluation results...")
        
        # Weighted aggregation
        weighted_losses = []
        weighted_accuracies = []
        weighted_precisions = []
        weighted_recalls = []
        weighted_f1s = []
        weighted_aucs = []
        total_samples = 0
        
        for cid, eval_res in results:
            metrics = eval_res.metrics or {}
            n_samples = eval_res.num_examples
            
            print(
                f"Client {cid}: {n_samples} samples, "
                f"loss: {eval_res.loss:.4f}, "
                f"acc: {metrics.get('accuracy', 0):.4f}, "
                f"prec: {metrics.get('precision', 0):.4f}, "
                f"rec: {metrics.get('recall', 0):.4f}, "
                f"f1: {metrics.get('f1', 0):.4f}, "
                f"auc: {metrics.get('auc', 0):.4f}"
            )
            
            weighted_losses.append(eval_res.loss * n_samples)
            weighted_accuracies.append(metrics.get("accuracy", 0) * n_samples)
            weighted_precisions.append(metrics.get("precision", 0) * n_samples)
            weighted_recalls.append(metrics.get("recall", 0) * n_samples)
            weighted_f1s.append(metrics.get("f1", 0) * n_samples)
            weighted_aucs.append(metrics.get("auc", 0) * n_samples)
            total_samples += n_samples
        
        # Store aggregated metrics
        agg_metrics = {
            "round": rnd,
            "loss": float(sum(weighted_losses) / total_samples) if total_samples > 0 else 0.0,
            "accuracy": float(sum(weighted_accuracies) / total_samples) if total_samples > 0 else 0.0,
            "precision": float(sum(weighted_precisions) / total_samples) if total_samples > 0 else 0.0,
            "recall": float(sum(weighted_recalls) / total_samples) if total_samples > 0 else 0.0,
            "f1": float(sum(weighted_f1s) / total_samples) if total_samples > 0 else 0.0,
            "auc": float(sum(weighted_aucs) / total_samples) if total_samples > 0 else 0.0,
        }
        
        self.history.append(agg_metrics)
        
        print(
            f"\n[ROUND {rnd}] AGGREGATED METRICS (weighted):\n"
            f"  Loss: {agg_metrics['loss']:.4f}\n"
            f"  Accuracy: {agg_metrics['accuracy']:.4f}\n"
            f"  Precision: {agg_metrics['precision']:.4f}\n"
            f"  Recall: {agg_metrics['recall']:.4f}\n"
            f"  F1: {agg_metrics['f1']:.4f}\n"
            f"  AUC: {agg_metrics['auc']:.4f}\n"
        )
        
        return super().aggregate_evaluate(rnd, results, failures)

def make_client_fn(cid: str, num_boost_round: int):
    """Create a client function for simulation."""
    cid_int = int(cid) + 1
    csv_path = f"data/partition_{cid_int}.csv"
    
    # Load data
    train_ds, test_ds, in_dim = load_client_data(csv_path)
    
    # Convert to numpy
    X_train = np.array([train_ds[i][0].numpy() for i in range(len(train_ds))])
    y_train = np.array([train_ds[i][1].numpy() for i in range(len(train_ds))])
    
    X_test = np.array([test_ds[i][0].numpy() for i in range(len(test_ds))])
    y_test = np.array([test_ds[i][1].numpy() for i in range(len(test_ds))])
    
    # XGBoost params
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
    
    return XGBoostClient(
        X_train, y_train,
        X_test, y_test,
        xgb_params=xgb_params,
        num_boost_round=num_boost_round
    )

if __name__ == "__main__":
    NUM_CLIENTS = 3
    NUM_ROUNDS = 20  # XGBoost typically needs fewer rounds
    NUM_BOOST_ROUND = 50  # Trees per client per round
    
    print("="*70)
    print("🌲 FEDERATED XGBOOST SIMULATION")
    print("="*70)
    print(f"Clients: {NUM_CLIENTS}")
    print(f"Rounds: {NUM_ROUNDS}")
    print(f"Boosting rounds per fit: {NUM_BOOST_ROUND}")
    print("="*70 + "\n")
    
    # Create strategy
    strategy = XGBoostFedAvgWithHistory(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
    )
    
    # Run simulation
    fl.simulation.start_simulation(
        client_fn=lambda cid: make_client_fn(cid, NUM_BOOST_ROUND),
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )
    
    # Save metrics history
    df = pd.DataFrame(strategy.history)
    df.to_csv("xgboost_simulation_metrics.csv", index=False)
    print("\n✅ Metrics saved to xgboost_simulation_metrics.csv")
    
    # Save global model
    if strategy.global_model_params is not None:
        print("\n💾 Saving global XGBoost model...")
        
        # Create a model instance and set parameters
        global_model = XGBoostModel()
        global_model.set_params(strategy.global_model_params[0])
        global_model.save("global_xgboost_model.ubj")
        
        print("✅ Global XGBoost model saved to global_xgboost_model.ubj")
    else:
        print("⚠️ No global model parameters available")
    
    # Print final results
    if len(strategy.history) > 0:
        final_metrics = strategy.history[-1]
        print("\n" + "="*70)
        print("🎯 FINAL RESULTS")
        print("="*70)
        print(f"Accuracy:  {final_metrics['accuracy']:.4f}")
        print(f"Precision: {final_metrics['precision']:.4f}")
        print(f"Recall:    {final_metrics['recall']:.4f}")
        print(f"F1 Score:  {final_metrics['f1']:.4f}")
        print(f"AUC:       {final_metrics['auc']:.4f}")
        print("="*70)