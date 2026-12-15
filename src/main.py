from pathlib import Path

from src.collaborative import UserBasedCF
from src.content_based_filter import run_content_based
from src.evaluation import evaluate_predictions
from src.features import build_content_matrix, build_user_profile
from src.preprocessing import load_and_preprocess_data


DATA_FOLDER = Path(__file__).parent.parent / "data"
OUTPUTS_FOLDER = Path(__file__).parent.parent / "outputs"


def main():
    movies, ratings_train, ratings_test = load_and_preprocess_data(DATA_FOLDER, OUTPUTS_FOLDER)

    C = build_content_matrix(movies)
    P = build_user_profile(ratings_train, C)
    print("Matrice de contenu (C) :")
    print(C.head())
    run_content_based(ratings_train, ratings_test, C, P, lams=(0, 1, 5, 20, 100), output_folder=OUTPUTS_FOLDER)

    cf_model = UserBasedCF(k=10, min_common=5)
    cf_model.fit(ratings_train)

    y_pred_cf = cf_model.predict(ratings_test, verbose=True)
    evaluate_predictions(
        y_true=ratings_test["rating"].to_numpy(),
        y_pred=y_pred_cf,
        model_name="User Based CF",
        fallback_rate=cf_model.fallback_rate
    )


if __name__ == "__main__":
    main()
