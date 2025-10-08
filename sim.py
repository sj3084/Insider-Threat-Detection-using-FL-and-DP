import flwr as fl
from utils import load_client_data
from model import TabularMLP
from client import FLClient
from torch.utils.data import DataLoader
import torch
import pandas as pd
from collections import OrderedDict
import argparse
import numpy as np

# Import both strategies
from server import LoggingFedAvg 
from server import DpLoggingFedAvg 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Global list to store gradient norms from all clients
COLLECTED_GRADIENT_NORMS = []

# --- 1. Argument Parsing ---
parser = argparse.ArgumentParser(description="Federated Learning Simulation with DP Tuning")
parser.add_argument(
    "--step", 
    type=int,
    default=0,
    help="Which step to run: 0=measure gradients, 1=test clipping only, 2=full DP"
)
parser.add_argument(
    "--clip_norm",
    type=float,
    default=1.0,
    help="Clipping norm for DP (use measured value from step 0)"
)
args = parser.parse_args()

# --- 2. Configuration based on Step ---
NUM_CLIENTS = 3
NUM_ROUNDS = 20  # Reduced for measurement phase
LEARNING_RATE = 1e-4

print("=" * 70)
if args.step == 0:
    print("🔬 STEP 0: MEASURING GRADIENT NORMS (Non-DP)")
    print("=" * 70)
    print("Purpose: Find the right clip_norm value")
    print("What to do: Look for the MEDIAN gradient norm in the output")
    print("=" * 70)
    
    GLOBAL_MODEL_SAVE_PATH = 'global_model_measure.pth'
    HISTORY_SAVE_PATH = 'simulation_metrics_measure.csv'
    STRATEGY_CLASS = LoggingFedAvg
    STRATEGY_KWARGS = {}
    MEASURE_GRADIENTS = True
    
elif args.step == 1:
    print("🔧 STEP 1: TESTING CLIPPING ONLY (DP with NO NOISE)")
    print("=" * 70)
    print(f"Clip Norm: {args.clip_norm}")
    print("Noise Multiplier: 0.0 (DISABLED)")
    print("=" * 70)
    print("Expected: Model should train successfully (F1 > 0, Loss decreasing)")
    print("If it fails: Increase --clip_norm value and try again")
    print("=" * 70)
    
    NUM_ROUNDS = 100  # Full rounds for actual training
    GLOBAL_MODEL_SAVE_PATH = 'global_model_clip_only.pth'
    HISTORY_SAVE_PATH = 'simulation_metrics_clip_only.csv'
    STRATEGY_CLASS = DpLoggingFedAvg
    CLIP_NORM = args.clip_norm
    NOISE_MULTIPLIER = 0.0  # NO NOISE IN STEP 1
    STRATEGY_KWARGS = {'clip_norm': CLIP_NORM, 'noise_multiplier': NOISE_MULTIPLIER}
    MEASURE_GRADIENTS = False
    
elif args.step == 2:
    print("🔐 STEP 2: FULL DIFFERENTIAL PRIVACY")
    print("=" * 70)
    print(f"Clip Norm: {args.clip_norm}")
    print("Noise Multiplier: 0.1")
    print("=" * 70)
    print("Expected: Model trains with some performance degradation")
    print("This is the privacy-utility tradeoff in action!")
    print("=" * 70)
    
    NUM_ROUNDS = 100  # Full rounds for actual training
    GLOBAL_MODEL_SAVE_PATH = 'global_model_dp.pth'
    HISTORY_SAVE_PATH = 'simulation_metrics_dp.csv'
    STRATEGY_CLASS = DpLoggingFedAvg
    CLIP_NORM = args.clip_norm
    NOISE_MULTIPLIER = 0.1  # NOISE ENABLED
    STRATEGY_KWARGS = {'clip_norm': CLIP_NORM, 'noise_multiplier': NOISE_MULTIPLIER}
    MEASURE_GRADIENTS = False
    
else:
    print("❌ Invalid step! Use --step 0, 1, or 2")
    exit(1)

def get_on_fit_config_fn(lr: float, local_epochs: int, measure_gradients: bool):
    """Return a function which configures client training."""
    def fit_config(server_round: int):
        config = {
            "lr": lr, 
            "local_epochs": local_epochs,
            "measure_gradients": measure_gradients
        }
        print(f"Round {server_round}: Sending config - measure_gradients={measure_gradients}")
        return config
    return fit_config

# Custom strategy wrapper to collect gradient norms
class GradientCollectingStrategy(LoggingFedAvg):
    """Wrapper strategy that collects gradient norms from client responses."""
    
    def aggregate_fit(self, server_round, results, failures):
        """Override to collect gradient norms before aggregation."""
        # Collect gradient norms from client metrics
        for _, fit_res in results:
            if hasattr(fit_res, 'metrics') and fit_res.metrics:
                if 'gradient_norm' in fit_res.metrics:
                    norm = fit_res.metrics['gradient_norm']
                    COLLECTED_GRADIENT_NORMS.append(norm)
                    print(f"  📊 Collected Gradient Norm: {norm:.4f}")
        
        # Call parent aggregation
        return super().aggregate_fit(server_round, results, failures)

def make_client_fn(cid: str):
    cid_int = int(cid) + 1
    csv_path = f"data/partition_{cid_int}.csv"
    
    # Load data
    train_ds, test_ds, in_dim, class_weights = load_client_data(csv_path) 
    
    model = TabularMLP(input_dim=in_dim, output_dim=2)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)
    
    client = FLClient(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=DEVICE,
        class_weights=class_weights
    )
    
    return client

if __name__ == "__main__":
    
    # Use custom strategy for Step 0 to collect gradient norms
    if args.step == 0:
        strategy = GradientCollectingStrategy(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=NUM_CLIENTS,
            min_evaluate_clients=NUM_CLIENTS,
            min_available_clients=NUM_CLIENTS,
            on_fit_config_fn=get_on_fit_config_fn(
                lr=LEARNING_RATE, 
                local_epochs=1,
                measure_gradients=True
            ),
            **STRATEGY_KWARGS
        )
    else:
        # Regular strategy for Steps 1 and 2
        strategy = STRATEGY_CLASS(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=NUM_CLIENTS,
            min_evaluate_clients=NUM_CLIENTS,
            min_available_clients=NUM_CLIENTS,
            on_fit_config_fn=get_on_fit_config_fn(
                lr=LEARNING_RATE, 
                local_epochs=1,
                measure_gradients=MEASURE_GRADIENTS
            ),
            **STRATEGY_KWARGS
        )
    
    # Run simulation
    print(f"\n🚀 Starting simulation with {NUM_ROUNDS} rounds...\n")
    
    fl.simulation.start_simulation(
        client_fn=make_client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )
    
    # Save metrics
    df = pd.DataFrame(strategy.history)
    df.to_csv(HISTORY_SAVE_PATH, index=False)
    print(f"\n✅ Metrics saved to {HISTORY_SAVE_PATH}")
    
    # Analyze gradient norms if measuring
    if args.step == 0:
        if len(COLLECTED_GRADIENT_NORMS) > 0:
            print("\n" + "=" * 70)
            print("📊 GRADIENT NORM ANALYSIS")
            print("=" * 70)
            print(f"Total measurements: {len(COLLECTED_GRADIENT_NORMS)}")
            print(f"Min:    {np.min(COLLECTED_GRADIENT_NORMS):.4f}")
            print(f"Median: {np.median(COLLECTED_GRADIENT_NORMS):.4f}")  # THIS IS YOUR CLIP_NORM!
            print(f"Mean:   {np.mean(COLLECTED_GRADIENT_NORMS):.4f}")
            print(f"Max:    {np.max(COLLECTED_GRADIENT_NORMS):.4f}")
            print("=" * 70)
            
            recommended_clip = np.median(COLLECTED_GRADIENT_NORMS)
            
            print(f"✨ RECOMMENDED CLIP_NORM: {recommended_clip:.4f}")
            print("=" * 70)
            print(f"\n💡 Next step: Run with --step 1 --clip_norm {recommended_clip:.4f}")
            print("=" * 70)
            
            # Also save to file for reference
            with open('recommended_clip_norm.txt', 'w') as f:
                f.write(f"Recommended clip_norm: {recommended_clip:.4f}\n")
                f.write(f"All measurements: {len(COLLECTED_GRADIENT_NORMS)}\n")
                f.write(f"Min: {np.min(COLLECTED_GRADIENT_NORMS):.4f}\n")
                f.write(f"Median: {np.median(COLLECTED_GRADIENT_NORMS):.4f}\n")
                f.write(f"Mean: {np.mean(COLLECTED_GRADIENT_NORMS):.4f}\n")
                f.write(f"Max: {np.max(COLLECTED_GRADIENT_NORMS):.4f}\n")
            print("📝 Recommendation saved to recommended_clip_norm.txt")
        else:
            print("\n⚠️ No gradient norms were collected. Check if measurement is enabled.")
    
    # Save the final global model
    if strategy.global_weights is not None:
        _, _, in_dim, _ = load_client_data("data/partition_1.csv") 
        global_model = TabularMLP(input_dim=in_dim, output_dim=2)
        
        try:
            from flwr.common import parameters_to_ndarrays
        except ImportError:
            def parameters_to_ndarrays(parameters):
                return parameters.tensors if hasattr(parameters, 'tensors') else parameters
            
        weight_arrays = parameters_to_ndarrays(strategy.global_weights)
        state_dict = OrderedDict()
        for k, v in zip(global_model.state_dict().keys(), weight_arrays):
            if hasattr(v, 'dtype') and v.dtype == 'object':
                v = v.astype('float32')
            state_dict[k] = torch.from_numpy(v)
            
        global_model.load_state_dict(state_dict)
        torch.save(global_model.state_dict(), GLOBAL_MODEL_SAVE_PATH)
        print(f"✅ Global model saved to {GLOBAL_MODEL_SAVE_PATH}")
    
    # Final step recommendations
    if args.step == 1:
        print("\n" + "=" * 70)
        print("📋 NEXT STEPS:")
        print("=" * 70)
        print("1. Check the metrics CSV - did the model train successfully?")
        print("   - Look at the final rows of simulation_metrics_clip_only.csv")
        print("   - F1 score should be > 0")
        print("   - Loss should decrease over rounds")
        print("\n2. If successful:")
        print(f"   Run: python sim.py --step 2 --clip_norm {args.clip_norm}")
        print("\n3. If failed (F1=0 or Loss exploding):")
        print(f"   Try higher clip_norm: python sim.py --step 1 --clip_norm {args.clip_norm * 2:.4f}")
        print("=" * 70)
    
    elif args.step == 2:
        print("\n" + "=" * 70)
        print("🎉 DP TRAINING COMPLETE!")
        print("=" * 70)
        print("Compare the results with your non-DP baseline.")
        print("Some performance loss is expected - this is the privacy cost!")
        print("=" * 70)