import torch
import torch.nn as nn
from flwr.client import NumPyClient
from flwr.common import NDArrays
import numpy as np
from typing import Dict, Tuple

class FLClient(NumPyClient):
    def __init__(self, model, train_loader, test_loader, device, class_weights=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.class_weights = class_weights
        
        # For measuring gradient norms
        self.gradient_norms = []
        
    def get_parameters(self, config: Dict[str, any]) -> NDArrays:
        """Return model parameters as a list of NumPy ndarrays."""
        return [val.cpu().numpy() for val in self.model.state_dict().values()]
    
    def set_parameters(self, parameters: NDArrays) -> None:
        """Set model parameters from a list of NumPy ndarrays."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
    
    def fit(self, parameters: NDArrays, config: Dict[str, any]) -> Tuple[NDArrays, int, Dict]:
        """Train the model and return updated parameters."""
        self.set_parameters(parameters)
        
        # Get hyperparameters from config
        lr = config.get("lr", 1e-3)
        local_epochs = config.get("local_epochs", 1)
        measure_gradients = config.get("measure_gradients", False)
        
        # Setup loss function with class weights
        if self.class_weights is not None:
            weights = torch.tensor(self.class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(local_epochs):
            for batch_idx, (X, y) in enumerate(self.train_loader):
                X, y = X.to(self.device), y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(X)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        # Get updated parameters
        updated_params = self.get_parameters(config={})
        
        # Prepare metrics dictionary
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        num_examples = len(self.train_loader.dataset)
        metrics = {"train_loss": avg_loss}
        
        # Measure gradient norm (difference between old and new parameters)
        if measure_gradients:
            gradient_norm = self._compute_update_norm(parameters, updated_params)
            self.gradient_norms.append(gradient_norm)
            metrics["gradient_norm"] = float(gradient_norm)  # Add to metrics for server
            print(f"  📊 Gradient L2 Norm: {gradient_norm:.4f}")
        
        return updated_params, num_examples, metrics
    
    def evaluate(self, parameters: NDArrays, config: Dict[str, any]) -> Tuple[float, int, Dict]:
        """Evaluate the model on the test set."""
        self.set_parameters(parameters)
        
        # Setup loss function with class weights
        if self.class_weights is not None:
            weights = torch.tensor(self.class_weights, dtype=torch.float32).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            criterion = nn.CrossEntropyLoss()
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X, y in self.test_loader:
                X, y = X.to(self.device), y.to(self.device)
                outputs = self.model(X)
                loss = criterion(outputs, y)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        
        avg_loss = total_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        
        return avg_loss, total, {"accuracy": accuracy}
    
    def _compute_update_norm(self, old_params: NDArrays, new_params: NDArrays) -> float:
        """Compute the L2 norm of the update (difference between old and new parameters)."""
        squared_norm = 0.0
        for old, new in zip(old_params, new_params):
            diff = new - old
            squared_norm += np.sum(diff ** 2)
        return np.sqrt(squared_norm)