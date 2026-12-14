from pathlib import Path

from code.features import build_content_matrix, build_user_profile
from code.preprocessing import load_and_preprocess_data


DATA_FOLDER = Path(__file__).parent.parent / "data"
OUTPUTS_FOLDER = Path(__file__).parent.parent / "outputs"


def main():
    movies, ratings_train, ratings_test = load_and_preprocess_data(DATA_FOLDER)

    C = build_content_matrix(movies)
    P = build_user_profile(ratings_train, C)


if __name__ == "__main__":
    main()
