import pandas as pd

from cleanup import keep_only_rated_movies, remove_movies_without_genres
from histogram import plot_movie_per_gender


DATA_PATH = "data/"


def main():
    movies = pd.read_csv(DATA_PATH + "movies.csv")
    ratings = pd.read_csv(DATA_PATH + "ratings.csv")
    print(f"movies.csv : {len(movies)}")
    print(f"ratings.csv : {len(ratings)}")

    movies = remove_movies_without_genres(movies)
    print(f"movies.csv avec genre: {len(movies)}")

    plot_movie_per_gender(movies, show=False)

    movies1, ratings1 = keep_only_rated_movies(movies, ratings, data_folder=DATA_PATH)
    print(f"movies1.csv : {len(movies1)}")
    print(f"ratings1.csv : {len(ratings1)}")
    

if __name__ == "__main__":
    main()
