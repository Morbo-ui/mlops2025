import json
import os
import pickle
import sys

import yaml


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def read_accuracy():
    """Read accuracy from metrics/metrics.json if present, else return None."""
    metrics_path = "metrics/metrics.json"
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return metrics.get("accuracy")


def validate_model():
    params = load_params()
    accuracy_min = params.get("accuracy_min")

    if accuracy_min is None:
        print("ERROR: accuracy_min is not defined in params.yaml")
        sys.exit(1)

    # Fail fast if the model is missing (declared dep in dvc.yaml).
    if not os.path.exists("models/model.pkl"):
        print("ERROR: models/model.pkl not found")
        sys.exit(1)
    with open("models/model.pkl", "rb") as f:
        pickle.load(f)

    accuracy = read_accuracy()
    if accuracy is None:
        print("ERROR: accuracy not found in metrics/metrics.json")
        sys.exit(1)

    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Accuracy min: {accuracy_min:.4f}")

    if accuracy < accuracy_min:
        print(f"Model validation FAILED: accuracy {accuracy:.4f} < {accuracy_min:.4f}")
        sys.exit(1)

    print("Model validation passed!")


if __name__ == "__main__":
    validate_model()
