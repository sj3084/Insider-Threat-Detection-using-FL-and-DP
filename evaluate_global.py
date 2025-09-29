# evaluate_global.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd
from model import TabularMLP
from utils import load_client_data

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Path to your final global model weights
GLOBAL_MODEL_PATH = "global_model.pth"

# Path to the unseen partition 4
CSV_PATH = "data/partition_4.csv"
BATCH_SIZE = 32


def evaluate_global(model, data_loader, loss_fn, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = loss_fn(out, y)
            total_loss += loss.item() * X.size(0)
            total_samples += X.size(0)

            probs = torch.softmax(out, dim=1)[:, 1]  # prob of positive class
            preds = out.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0  # if only one class present

    metrics = {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }

    return metrics


if __name__ == "__main__":
    # Load the unseen dataset - fix: load_client_data returns 4 values including scaler and in_dim
    train_ds, test_ds, scaler, in_dim = load_client_data(CSV_PATH)
    # Use test_ds for evaluation (the holdout portion)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Load global model weights
    try:
        saved_state_dict = torch.load(GLOBAL_MODEL_PATH, map_location=DEVICE)
        print(f"✅ Loaded global model from {GLOBAL_MODEL_PATH}")
    except FileNotFoundError:
        print(f"❌ Error: Could not find global model at {GLOBAL_MODEL_PATH}")
        print("Make sure you have run the federated learning simulation first.")
        exit(1)

    # Initialize model using the dimensions from load_client_data
    # This ensures consistency with how the model was trained
    model = TabularMLP(input_dim=in_dim, output_dim=2)  # assuming binary classification
    model.load_state_dict(saved_state_dict)
    model.to(DEVICE)

    print(f"Model architecture: {in_dim} -> hidden -> 2 classes")
    print(f"Using device: {DEVICE}")

    # Loss function
    loss_fn = nn.CrossEntropyLoss()

    # Check if test dataset is empty
    if len(test_ds) == 0:
        print("❌ Error: Test dataset is empty. Check your data loading.")
        exit(1)
    
    print(f"Evaluating on {len(test_ds)} samples...")

    # Evaluate
    metrics = evaluate_global(model, test_loader, loss_fn, DEVICE)

    print("\n" + "="*50)
    print("✅ Global Model Evaluation on Unseen Dataset (Partition 4)")
    print("="*50)
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")
    print("="*50)

    # Optionally save metrics
    pd.DataFrame([metrics]).to_csv("global_eval_metrics.csv", index=False)
    print("✅ Saved metrics to global_eval_metrics.csv")