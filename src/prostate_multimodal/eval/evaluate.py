"""
CLI for evaluating a trained model.
"""
import hydra
from omegaconf import DictConfig
import torch
from .metrics import auroc, f1, sensitivity_specificity, expected_calibration_error
from .calibration import plot_reliability_diagram
import matplotlib.pyplot as plt

@hydra.main(config_path="../config", config_name="evaluate", version_base=None)
def main(cfg: DictConfig):
    # Load model from checkpoint
    # For now, using a dummy model
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 1),
        torch.nn.Sigmoid()
    )
    # model.load_state_dict(torch.load(cfg.checkpoint_path))
    model.eval()

    # Load test data
    # For now, using dummy data
    y_true = torch.randint(0, 2, (100,)).float()
    y_pred = torch.rand(100).float()

    # Compute metrics
    auc = auroc(y_true, y_pred)
    f1_score = f1(y_true, y_pred)
    sens, spec = sensitivity_specificity(y_true, y_pred)
    ece = expected_calibration_error(y_true, y_pred)

    print(f"AUROC: {auc:.4f}")
    print(f"F1 Score: {f1_score:.4f}")
    print(f"Sensitivity: {sens:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"ECE: {ece:.4f}")

    # Plot reliability diagram
    fig, ax = plt.subplots()
    plot_reliability_diagram(y_true, y_pred, ax=ax)
    plt.savefig("reliability_diagram.png")
    print("Reliability diagram saved to reliability_diagram.png")

if __name__ == "__main__":
    main()
