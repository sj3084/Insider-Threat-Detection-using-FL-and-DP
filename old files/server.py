# server.py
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

        losses, accuracies, precisions, recalls, f1s, aucs = [], [], [], [], [], []

        for cid, eval_res in results:
            metrics = eval_res.metrics or {}
            print(
                f"Client {cid} evaluated on {eval_res.num_examples} samples, "
                f"loss: {eval_res.loss:.4f}, "
                f"accuracy: {metrics.get('accuracy', 0):.4f}, "
                f"precision: {metrics.get('precision', 0):.4f}, "
                f"recall: {metrics.get('recall', 0):.4f}, "
                f"f1: {metrics.get('f1', 0):.4f}, "
                f"auc: {metrics.get('auc', 0):.4f}"
            )

            losses.append(eval_res.loss)
            accuracies.append(metrics.get("accuracy", 0))
            precisions.append(metrics.get("precision", 0))
            recalls.append(metrics.get("recall", 0))
            f1s.append(metrics.get("f1", 0))
            aucs.append(metrics.get("auc", 0))

        # Aggregate by mean
        agg_metrics = {
            "loss": np.mean(losses) if losses else 0.0,
            "accuracy": np.mean(accuracies) if accuracies else 0.0,
            "precision": np.mean(precisions) if precisions else 0.0,
            "recall": np.mean(recalls) if recalls else 0.0,
            "f1": np.mean(f1s) if f1s else 0.0,
            "auc": np.mean(aucs) if aucs else 0.0,
        }

        duration = time.time() - start_time
        print(
            f"[ROUND {rnd}] Eval aggregated -> "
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
        fraction_evaluate=1.0,  # ✅ Now actually evaluates each round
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
    

"""
# server.py
import argparse
import flwr as fl
import torch
import time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LoggingFedAvg(fl.server.strategy.FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        start_time = time.time()
        print(f"\n[ROUND {rnd}] Starting aggregation...")

        for cid, fit_res in results:
            metrics = fit_res.metrics or {}
            print(
                f"Client {cid} trained on {fit_res.num_examples} samples, "
                f"loss: {metrics.get('loss', 0):.4f}, "
                f"accuracy: {metrics.get('accuracy', 0):.4f}"
            )

        aggregated_weights = super().aggregate_fit(rnd, results, failures)
        duration = time.time() - start_time
        print(f"[ROUND {rnd}] Aggregation finished in {duration:.2f}s\n")
        return aggregated_weights


def start_server(num_rounds: int = 10):
    strategy = LoggingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=3,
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
"""

"""
# server.py
import argparse
import flwr as fl
import torch
from model import TabularMLP
import time

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_DIM = 36
NUM_CLASSES = 2

class LoggingFedAvg(fl.server.strategy.FedAvg):

    def aggregate_fit(self, rnd, results, failures):
        start_time = time.time()
        print(f"\n[ROUND {rnd}] Starting aggregation...")

        # Log client metrics
        for cid, fit_res in results:
            metrics = fit_res.metrics or {}
            print(
                f"Client {cid} trained on {fit_res.num_examples} samples, "
                f"loss: {metrics.get('loss', 'N/A'):.4f}, "
                f"accuracy: {metrics.get('accuracy', 'N/A'):.4f}"
            )

        aggregated_weights = super().aggregate_fit(rnd, results, failures)
        duration = time.time() - start_time
        print(f"[ROUND {rnd}] Aggregation finished in {duration:.2f}s\n")
        return aggregated_weights
    
def start_server(num_rounds: int = 10):

    # --- Use custom LoggingFedAvg strategy ---
    strategy = LoggingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,  # no global evaluation
        min_fit_clients=3,
        min_available_clients=3,
    )

    # --- Start Flower server ---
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
"""