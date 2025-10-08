# utils.py
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import torch
from torch.utils.data import TensorDataset


def load_client_data(csv_path):
    df = pd.read_csv(csv_path)

    # --- Encode user ---
    le = LabelEncoder()
    df["user_encoded"] = le.fit_transform(df["user"])

    # --- Parse datetime ---
    df["first_use_date"] = pd.to_datetime(df["first_use_date"], errors="coerce")
    df["first_use_year"] = df["first_use_date"].dt.year.fillna(0).astype(int)
    df["first_use_month"] = df["first_use_date"].dt.month.fillna(0).astype(int)
    df["first_use_day"] = df["first_use_date"].dt.day.fillna(0).astype(int)
    df["first_use_hour"] = df["first_use_date"].dt.hour.fillna(0).astype(int)

    # Drop unnecessary cols
    df = df.drop(columns=["user", "first_use_date"])

    # --- Features & labels ---
    X = df.drop(columns=["malicious"])  # already standardized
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

"""
# utils.py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import torch
from torch.utils.data import TensorDataset


def load_client_data(csv_path):
    df = pd.read_csv(csv_path)

    # --- Encode user ---
    le = LabelEncoder()
    df["user_encoded"] = le.fit_transform(df["user"])

    # --- Parse datetime ---
    df["first_use_date"] = pd.to_datetime(df["first_use_date"], errors="coerce")
    df["first_use_year"] = df["first_use_date"].dt.year.fillna(0).astype(int)
    df["first_use_month"] = df["first_use_date"].dt.month.fillna(0).astype(int)
    df["first_use_day"] = df["first_use_date"].dt.day.fillna(0).astype(int)
    df["first_use_hour"] = df["first_use_date"].dt.hour.fillna(0).astype(int)

    df = df.drop(columns=["user", "first_use_date"])

    # --- Features & labels ---
    X = df.drop(columns=["malicious"])  # ✅ FIX: drop only malicious (potential_threat already dropped earlier)
    y = df["malicious"].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)

    n = len(dataset)
    train_size = int(0.8 * n)
    test_size = n - train_size
    train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, test_size])

    in_dim = X.shape[1]
    return train_ds, test_ds, scaler, in_dim
"""

"""
# utils.py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import TensorDataset

def load_client_data(csv_path):
    df = pd.read_csv(csv_path)

    # --- Handle 'user' (Label Encoding) ---
    le = LabelEncoder()
    df["user_encoded"] = le.fit_transform(df["user"])

    # --- Handle 'first_use_date' (Datetime features) ---
    df["first_use_date"] = pd.to_datetime(df["first_use_date"], errors="coerce", format="%d-%m-%Y %H:%M")
    df["first_use_year"] = df["first_use_date"].dt.year.fillna(0).astype(int)
    df["first_use_month"] = df["first_use_date"].dt.month.fillna(0).astype(int)
    df["first_use_day"] = df["first_use_date"].dt.day.fillna(0).astype(int)
    df["first_use_hour"] = df["first_use_date"].dt.hour.fillna(0).astype(int)

    # Drop original string columns
    df = df.drop(columns=["user", "first_use_date"])  # drop raw strings
    # encoded features (user_encoded + year/month/day/hour) remain in df


    # --- Separate features and labels ---
    X = df.drop(columns=["potential_threat", "malicious"])
    y = df["malicious"].astype(int)  # <-- classification target

    # --- Scale numeric features ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Convert to PyTorch tensors ---
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)

    # --- Split train/test ---
    n = len(dataset)
    train_size = int(0.8 * n)
    test_size = n - train_size
    train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, test_size])

    in_dim = X.shape[1]  # updated input dimension

    return train_ds, test_ds, scaler, in_dim
"""