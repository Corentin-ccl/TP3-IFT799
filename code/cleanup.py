import pandas as pd


def remove_movies_without_genres(movies: pd.DataFrame) -> pd.DataFrame:
    return movies[movies["genres"].notna() & (movies["genres"] != "(no genres listed)")]


def keep_only_rated_movies(movies: pd.DataFrame, ratings: pd.DataFrame, data_folder: str = "data/") -> tuple[pd.DataFrame, pd.DataFrame]:
    movies1 = remove_movies_without_genres(movies)
    ratedIds = ratings["movieId"].unique()
    movies1 = movies1[movies1["movieId"].isin(ratedIds)]
    movies1.to_csv(data_folder + "movies1.csv", index=False)

    ratings1 = ratings[ratings["movieId"].isin(movies1["movieId"])]
    ratings1 = round_note(ratings1)
    ratings1.to_csv(data_folder + "ratings1.csv", index=False)

    return movies1, ratings1


def round_note(ratings: pd.DataFrame) -> pd.DataFrame:
    ratings["rating"] = ratings["rating"].replace({
        5.5: 5,
        4.5: 4,
        3.5: 3,
        2.5: 2,
        1.5: 1,
        0.5: 0
    })
    return ratings
