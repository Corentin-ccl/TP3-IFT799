import numpy as np

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Modèle",
    fallback_rate: float | None = None,
) -> dict[str, float]:
    pass