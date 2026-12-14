from pathlib import Path

from src.features import build_content_matrix, build_user_profile
from src.preprocessing import load_and_preprocess_data


DATA_FOLDER = Path(__file__).parent.parent / "data"
OUTPUTS_FOLDER = Path(__file__).parent.parent / "outputs"


def main():
    movies, ratings_train, ratings_test = load_and_preprocess_data(DATA_FOLDER, OUTPUTS_FOLDER)

    C = build_content_matrix(movies)
    P = build_user_profile(ratings_train, C)


if __name__ == "__main__":
    main()
