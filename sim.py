# sim.py
import flwr as fl
from utils import load_client_data
from model import TabularMLP
from client import FLClient
from torch.utils.data import DataLoader
import torch
from server import LoggingFedAvg
import pandas as pd
from collections import OrderedDict

class LoggingFedAvgWithHistory(LoggingFedAvg):
    """Extension of LoggingFedAvg that stores aggregated metrics and global weights."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = []  # store metrics per round
        self.global_weights = None  # store last aggregated weights

    def aggregate_fit(self, rnd, results, failures):
        aggregated_result = super().aggregate_fit(rnd, results, failures)
        # aggregated_result is a tuple (parameters, metrics)
        if aggregated_result is not None:
            self.global_weights = aggregated_result[0]  # store only the parameters part
        return aggregated_result

    def aggregate_evaluate(self, rnd, results, failures):
        agg_res = super().aggregate_evaluate(rnd, results, failures)

        # store metrics
        losses, accuracies, precisions, recalls, f1s, aucs = [], [], [], [], [], []
        for _, eval_res in results:
            metrics = eval_res.metrics or {}
            losses.append(eval_res.loss)
            accuracies.append(metrics.get("accuracy", 0))
            precisions.append(metrics.get("precision", 0))
            recalls.append(metrics.get("recall", 0))
            f1s.append(metrics.get("f1", 0))
            aucs.append(metrics.get("auc", 0))

        self.history.append({
            "round": rnd,
            "loss": float(sum(losses) / len(losses)) if losses else 0.0,
            "accuracy": float(sum(accuracies) / len(accuracies)) if accuracies else 0.0,
            "precision": float(sum(precisions) / len(precisions)) if precisions else 0.0,
            "recall": float(sum(recalls) / len(recalls)) if recalls else 0.0,
            "f1": float(sum(f1s) / len(f1s)) if f1s else 0.0,
            "auc": float(sum(aucs) / len(aucs)) if aucs else 0.0,
        })

        return agg_res


def make_client_fn(cid: str):
    cid_int = int(cid) + 1
    csv_path = f"data/partition_{cid_int}.csv"

    train_ds, test_ds, scaler, in_dim = load_client_data(csv_path)
    model = TabularMLP(input_dim=in_dim, output_dim=2)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)

    return FLClient(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device="cpu",
        loss_fn=torch.nn.CrossEntropyLoss(),
    )


if __name__ == "__main__":
    NUM_CLIENTS = 3
    NUM_ROUNDS = 100

    strategy = LoggingFedAvgWithHistory(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
    )

    # Run simulation
    fl.simulation.start_simulation(
        client_fn=make_client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    # Save metrics
    df = pd.DataFrame(strategy.history)
    df.to_csv("simulation_metrics.csv", index=False)
    print("✅ Metrics saved to simulation_metrics.csv")

    # ----------------------------
    # Save the final global model
    # ----------------------------
    if strategy.global_weights is not None:
        _, _, _, in_dim = load_client_data("data/partition_1.csv")
        global_model = TabularMLP(input_dim=in_dim, output_dim=2)

        try:
            # For Flower 1.22.0, try different import paths
            try:
                from flwr.common import parameters_to_ndarrays
            except ImportError:
                try:
                    from flwr.common.parameter import parameters_to_ndarrays
                except ImportError:
                    # Fallback: access tensors directly
                    def parameters_to_ndarrays(parameters):
                        return parameters.tensors if hasattr(parameters, 'tensors') else parameters
            
            # Convert Parameters to numpy arrays
            weight_arrays = parameters_to_ndarrays(strategy.global_weights)
            
            # Convert numpy arrays to state_dict
            state_dict = OrderedDict()
            for k, v in zip(global_model.state_dict().keys(), weight_arrays):
                # Ensure the array is a supported numpy dtype
                if hasattr(v, 'dtype') and v.dtype == 'object':
                    # Handle object arrays by converting to float32
                    v = v.astype('float32')
                state_dict[k] = torch.from_numpy(v)
            
            global_model.load_state_dict(state_dict)
            torch.save(global_model.state_dict(), "global_model.pth")
            print("✅ Global model saved to global_model.pth")
            
        except Exception as e:
            print(f"⚠️ Could not save global model: {e}")
            print("Trying alternative approach...")
            
            # Alternative approach: access the underlying data directly
            try:
                if hasattr(strategy.global_weights, 'tensors'):
                    weight_arrays = strategy.global_weights.tensors
                elif isinstance(strategy.global_weights, list):
                    weight_arrays = strategy.global_weights
                else:
                    print(f"Global weights type: {type(strategy.global_weights)}")
                    if hasattr(strategy.global_weights, '__dict__'):
                        print("Global weights attributes:", list(strategy.global_weights.__dict__.keys()))
                    raise ValueError("Cannot extract weight arrays")
                
                state_dict = OrderedDict()
                for k, v in zip(global_model.state_dict().keys(), weight_arrays):
                    if hasattr(v, 'dtype') and v.dtype == 'object':
                        v = v.astype('float32')
                    state_dict[k] = torch.from_numpy(v)
                
                global_model.load_state_dict(state_dict)
                torch.save(global_model.state_dict(), "global_model.pth")
                print("✅ Global model saved to global_model.pth (using fallback method)")
                
            except Exception as e2:
                print(f"⚠️ Fallback also failed: {e2}")
    else:
        print("⚠️ No global weights available to save")

"""
# sim.py
import flwr as fl
from utils import load_client_data
from model import TabularMLP
from client import FLClient
from torch.utils.data import DataLoader
import torch

def make_client_fn(cid: str):
    
    #cid is now a string like "0", "1", etc.
    
    cid_int = int(cid) + 1  # adjust for 1-based CSV naming
    csv_path = f"data/partition_{cid_int}.csv"

    train_ds, test_ds, scaler, in_dim = load_client_data(csv_path)
    model = TabularMLP(input_dim=in_dim, output_dim=2)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)

    return FLClient(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device="cpu",
        loss_fn=torch.nn.CrossEntropyLoss()
    )

if __name__ == "__main__":
    NUM_CLIENTS = 3
    NUM_ROUNDS = 10

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
    )

    hist = fl.simulation.start_simulation(
        client_fn=make_client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    print("Simulation finished.")
"""

"""
# sim.py
import flwr as fl
from utils import load_client_data
from model import TabularMLP
from client import FLClient
from torch.utils.data import DataLoader
import torch

def make_client_fn(cid):
    csv_path = f"data/client_{cid}.csv"
    train_ds, test_ds, scaler, in_dim = load_client_data(csv_path)
    model = TabularMLP(in_dim)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)
    return FLClient(model, train_loader, test_loader, device="cpu")

if __name__ == "__main__":
    client_ids = ["1", "2", "3"]  # training clients
    clients = [make_client_fn(cid) for cid in client_ids]

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_eval=0.0,
        min_fit_clients=3,
        min_available_clients=3,
    )

    hist = fl.simulation.start_simulation(
        client_fn=lambda cid: clients[int(cid)],  # this lambda is a bit hacky; Flower simulation expects numeric ids
        num_clients=3,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )

    # hist is training history; to get final params you'd extract them from strategy
    print("Simulation finished.")
"""