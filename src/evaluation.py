import numpy as np

def evaluate_predictions(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Modèle",
        fallback_rate: float | None = None,
    ) -> dict[str, float]:
    
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    print(f"{model_name}: MAE = {mae:.3f}, RMSE = {rmse:.3f}")
    if fallback_rate is not None:
        print(f"{model_name}: Fallback Rate = {fallback_rate:.3f}")

    return {"MAE": mae, "RMSE": rmse}