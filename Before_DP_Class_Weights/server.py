import argparse
import flwr as fl
import torch
import time
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class LoggingFedAvg(fl.server.strategy.FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        start_time = time.time()
        print(f"\n[ROUND {rnd}] Starting training aggregation...")
        
        for cid, fit_res in results:
            metrics = fit_res.metrics or {}
            print(
                f"Client {cid} trained on {fit_res.num_examples} samples, "
                f"loss: {metrics.get('loss', 0):.4f}, "
                f"accuracy: {metrics.get('accuracy', 0):.4f}"
            )
        
        aggregated_weights = super().aggregate_fit(rnd, results, failures)
        duration = time.time() - start_time
        print(f"[ROUND {rnd}] Training aggregation finished in {duration:.2f}s\n")
        
        return aggregated_weights
    
    def aggregate_evaluate(self, rnd, results, failures):
        start_time = time.time()
        print(f"[ROUND {rnd}] Starting evaluation aggregation...")
        
        # Collect metrics with sample counts for weighted aggregation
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
                f"Client {cid} evaluated on {n_samples} samples, "
                f"loss: {eval_res.loss:.4f}, "
                f"accuracy: {metrics.get('accuracy', 0):.4f}, "
                f"precision: {metrics.get('precision', 0):.4f}, "
                f"recall: {metrics.get('recall', 0):.4f}, "
                f"f1: {metrics.get('f1', 0):.4f}, "
                f"auc: {metrics.get('auc', 0):.4f}"
            )
            
            # Weight by number of samples
            weighted_losses.append(eval_res.loss * n_samples)
            weighted_accuracies.append(metrics.get("accuracy", 0) * n_samples)
            weighted_precisions.append(metrics.get("precision", 0) * n_samples)
            weighted_recalls.append(metrics.get("recall", 0) * n_samples)
            weighted_f1s.append(metrics.get("f1", 0) * n_samples)
            weighted_aucs.append(metrics.get("auc", 0) * n_samples)
            total_samples += n_samples
        
        # Compute weighted averages
        agg_metrics = {
            "loss": sum(weighted_losses) / total_samples if total_samples > 0 else 0.0,
            "accuracy": sum(weighted_accuracies) / total_samples if total_samples > 0 else 0.0,
            "precision": sum(weighted_precisions) / total_samples if total_samples > 0 else 0.0,
            "recall": sum(weighted_recalls) / total_samples if total_samples > 0 else 0.0,
            "f1": sum(weighted_f1s) / total_samples if total_samples > 0 else 0.0,
            "auc": sum(weighted_aucs) / total_samples if total_samples > 0 else 0.0,
        }
        
        duration = time.time() - start_time
        print(
            f"[ROUND {rnd}] Eval aggregated (weighted) -> "
            f"loss: {agg_metrics['loss']:.4f}, "
            f"accuracy: {agg_metrics['accuracy']:.4f}, "
            f"precision: {agg_metrics['precision']:.4f}, "
            f"recall: {agg_metrics['recall']:.4f}, "
            f"f1: {agg_metrics['f1']:.4f}, "
            f"auc: {agg_metrics['auc']:.4f} "
            f"(took {duration:.2f}s)\n"
        )
        
        return super().aggregate_evaluate(rnd, results, failures)

def start_server(num_rounds: int = 10):
    strategy = LoggingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
    )
    
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    
    start_server(args.rounds)