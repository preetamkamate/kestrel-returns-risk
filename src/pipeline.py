"""CLI entrypoint to run the full Kestrel Home ML training and prediction pipeline."""

from __future__ import annotations

import argparse
import json

from src.prediction.predict import run_batch_prediction
from src.training.train import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kestrel Home Returns Risk ML pipeline.")
    parser.add_argument("--val-fraction", type=float, default=0.20, help="Chronological validation fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    train_res = run_training_pipeline(val_fraction=args.val_fraction, random_state=args.seed)
    pred_res = run_batch_prediction()
    print(json.dumps({"training": train_res["metadata"], "prediction": pred_res}, indent=2))


if __name__ == "__main__":
    main()
