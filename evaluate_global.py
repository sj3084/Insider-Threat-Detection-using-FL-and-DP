import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd
import os
from model import TabularMLP 
from utils import load_client_data

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Updated to check for both model paths
GLOBAL_MODEL_PATH_DP = "global_model_dp.pth"
GLOBAL_MODEL_PATH_NON_DP = "global_model.pth" # Assuming this is your non-DP model's name
CSV_PATH = "data/partition_4.csv"
BATCH_SIZE = 32

# --- UPDATED FUNCTION FOR VISUALIZATION ---
def save_final_metrics(results_dict, filename):
    """Saves final evaluation metrics to a two-column CSV (Metric, Value) for visualization."""
    try:
        # Round values to 4 decimal places for consistent and reliable CSV saving
        rounded_results = {k: round(v, 4) for k, v in results_dict.items()}
        
        # Convert dictionary to DataFrame with Metric and Value columns
        df = pd.DataFrame(rounded_results.items(), columns=['Metric', 'Value'])
        
        # Ensure 'Metric' column is capitalized for consistency with visualization script
        df['Metric'] = df['Metric'].str.title()
        
        # We don't need pd.to_numeric here since we pre-rounded the dictionary values.
        df.to_csv(filename, index=False)
        print(f"✅ Saved final evaluation metrics to: {filename}")
    except Exception as e:
        print(f"❌ Error saving final metrics to {filename}: {e}")

# Evaluation function
def evaluate_global(model, data_loader, loss_fn, device):
    """Evaluates the model on the test dataset and returns a dictionary of metrics."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            # Use unweighted loss for final evaluation
            loss = loss_fn(out, y) 
            total_loss += loss.item() * X.size(0)
            total_samples += X.size(0)

            # Use torch.sigmoid for binary classification, but softmax is fine if model is 2-output
            # If the model output is logits for two classes, softmax[:, 1] gives probability of class 1.
            probs = torch.softmax(out, dim=1)[:, 1]
            preds = out.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    # Check for presence of both classes, required for AUC
    if len(set(all_labels)) < 2:
        print("Warning: Only one class present in test labels. AUC cannot be calculated.")
        auc = 0.0
    else:
        try:
            # AUC calculation requires probabilities
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = 0.0 # Should not happen if classes are present

    metrics = {
        "Loss": avg_loss,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "AUC": auc,
    }
    
    # Rounding here for display only, UNROUNDED values are passed to save_final_metrics
    rounded_metrics = {k: round(v, 4) for k, v in metrics.items()}

    return metrics, rounded_metrics


def load_and_evaluate(model_path, model_name, data_loader, loss_fn, in_dim, device, save_filename):
    """Handles loading, evaluation, display, and saving for a single model."""
    if not os.path.exists(model_path):
        print(f"❌ Model file not found for {model_name} at: {model_path}. Skipping evaluation.")
        return

    try:
        saved_state_dict = torch.load(model_path, map_location=device)
        print(f"✅ Loaded {model_name} model from {model_path}")
    except Exception as e:
        print(f"❌ Error loading model {model_name} from {model_path}: {e}")
        return

    model = TabularMLP(input_dim=in_dim, output_dim=2)
    model.load_state_dict(saved_state_dict)
    model.to(device)

    # Perform evaluation
    metrics, rounded_metrics = evaluate_global(model, data_loader, loss_fn, device)

    print("\n" + "="*50)
    print(f"✅ {model_name} Evaluation on Unseen Dataset (Partition 4)")
    print("="*50)
    for k, v in rounded_metrics.items():
        print(f"{k}: {v}")
    print("="*50)

    # Save metrics to the specific file required by visualize_results.py
    save_final_metrics(metrics, save_filename)


if __name__ == "__main__":
    # Load data: train_ds, test_ds, in_dim, class_weights_unused
    train_ds, test_ds, in_dim, _ = load_client_data(CSV_PATH) 
    
    # Define UNWEIGHTED Loss for true loss evaluation on test set
    loss_fn = nn.CrossEntropyLoss()
    
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    if len(test_ds) == 0:
        print("❌ Error: Test dataset is empty. Check your data loading.")
        exit(1)
    
    print(f"Evaluating on {len(test_ds)} samples from {CSV_PATH}...")

    # --- Scenario 3: Evaluate Non-DP Model (Weights only) ---
    load_and_evaluate(
        GLOBAL_MODEL_PATH_NON_DP, 
        "Non-DP Weights Model (Scenario 3)", 
        test_loader, 
        loss_fn, 
        in_dim, 
        DEVICE, 
        'final_non_dp_eval.csv'
    )
    
    # --- Scenario 4: Evaluate DP Model (DP + Weights) ---
    load_and_evaluate(
        GLOBAL_MODEL_PATH_DP, 
        "DP + Weights Model (Scenario 4)", 
        test_loader, 
        loss_fn, 
        in_dim, 
        DEVICE, 
        'final_dp_eval.csv'
    )
    
    print("\nEvaluation complete. Generated final_non_dp_eval.csv and final_dp_eval.csv.")
