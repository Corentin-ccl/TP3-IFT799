from pathlib import Path

from src.content_based_filter import run_content_based
from src.content_based_filterV1 import run_cosine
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


if __name__ == "__main__":
    main()
