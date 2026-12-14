import pandas as pd
from pathlib import Path

from preprocessing import keep_only_rated_movies, plot_movie_per_gender, remove_movies_without_genres


DATA_FOLDER = Path("data")
OUTPUTS_FOLDER = Path("outputs")


def main():
    movies = pd.read_csv(DATA_FOLDER / "raw" / "movies.csv")
    ratings = pd.read_csv(DATA_FOLDER / "raw" / "ratings.csv")

    plot_movie_per_gender(movies, show=False, output_folder=OUTPUTS_FOLDER)

    movies1, ratings1 = keep_only_rated_movies(movies, ratings, data_folder=DATA_FOLDER / "processed")


if __name__ == "__main__":
    main()
