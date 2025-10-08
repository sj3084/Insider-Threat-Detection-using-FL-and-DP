from sklearn.preprocessing import LabelEncoder
import pandas as pd
import torch
from torch.utils.data import TensorDataset

def load_client_data(csv_path):
    df = pd.read_csv(csv_path)
    
    # --- Parse datetime ---
    df["first_use_date"] = pd.to_datetime(df["first_use_date"], errors="coerce")
    df["first_use_year"] = df["first_use_date"].dt.year.fillna(0).astype(int)
    df["first_use_month"] = df["first_use_date"].dt.month.fillna(0).astype(int)
    df["first_use_day"] = df["first_use_date"].dt.day.fillna(0).astype(int)
    df["first_use_hour"] = df["first_use_date"].dt.hour.fillna(0).astype(int)
    
    # Drop unnecessary cols (removed user_encoded to prevent overfitting on user IDs)
    df = df.drop(columns=["user", "first_use_date"], errors='ignore')
    
    # --- Features & labels ---
    X = df.drop(columns=["malicious"])  # Data is already standardized
    y = df["malicious"].astype(int)
    
    X_tensor = torch.tensor(X.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.long)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    
    # Train-test split
    n = len(dataset)
    train_size = int(0.8 * n)
    test_size = n - train_size
    train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    in_dim = X.shape[1]
    
    return train_ds, test_ds, in_dim