import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def remove_movies_without_genres(movies: pd.DataFrame) -> pd.DataFrame:
    return movies[movies["genres"].notna() & (movies["genres"] != "(no genres listed)")]


def plot_movie_per_genre(movies: pd.DataFrame, output_folder: Path, show: bool = True) -> None:
    movies = remove_movies_without_genres(movies)

    count_genres = movies["genres"].str.split("|").explode().value_counts()

    count_genres.plot(kind="bar", title="Nombre de films par genre")
    plt.xlabel("Genres")
    plt.ylabel("Nombre de films")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_folder / "movie_per_genre.png")
    plt.close()

    if show:
        plt.show()


def keep_only_rated_movies(movies: pd.DataFrame, ratings: pd.DataFrame, data_folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    movies1 = remove_movies_without_genres(movies)
    ratedIds = ratings["movieId"].unique()
    movies1 = movies1[movies1["movieId"].isin(ratedIds)]
    movies1.to_csv(data_folder / "processed" / "movies1.csv", index=False)

    ratings1 = ratings[ratings["movieId"].isin(movies1["movieId"])]
    ratings1 = round_note(ratings1)
    ratings1.to_csv(data_folder / "processed" / "ratings1.csv", index=False)

    return movies1, ratings1


def round_note(ratings: pd.DataFrame) -> pd.DataFrame:
    ratings["rating"] = ratings["rating"].replace({
        5.5: 5,
        4.5: 4,
        3.5: 3,
        2.5: 2,
        1.5: 1,
        0.5: 1
    }).astype(int)
    return ratings


def split_data(ratings: pd.DataFrame, data_folder: Path, test_size: float = 0.2, random_state: int = 42, ) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(ratings, test_size=test_size, random_state=random_state, shuffle=True)
    train.to_csv(data_folder / "processed" / "ratings_apprentissage.csv", index=False)
    test.to_csv(data_folder / "processed" / "ratings_evaluation.csv", index=False)
    return train, test


def load_data(data_folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = pd.read_csv(data_folder / "raw" / "movies.csv")
    ratings = pd.read_csv(data_folder / "raw" / "ratings.csv")
    return movies, ratings


def load_and_preprocess_data(data_folder: Path, output_folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    already_exists = (data_folder / "processed" / "movies1.csv").exists() and \
                     (data_folder / "processed" / "ratings_apprentissage.csv").exists() and \
                     (data_folder / "processed" / "ratings_evaluation.csv").exists()
    if already_exists:
        movies = pd.read_csv(data_folder / "processed" / "movies1.csv")
        ratings_train = pd.read_csv(data_folder / "processed" / "ratings_apprentissage.csv")
        ratings_test = pd.read_csv(data_folder / "processed" / "ratings_evaluation.csv")
        return movies, ratings_train, ratings_test

    movies, ratings = load_data(data_folder)
    plot_movie_per_genre(movies, output_folder=output_folder, show=False)
    movies1, ratings1 = keep_only_rated_movies(movies, ratings, data_folder)
    train, test = split_data(ratings1, data_folder)
    return movies1, train, test