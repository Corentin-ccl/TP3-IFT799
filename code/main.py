import pandas as pd

from histogram import movie_per_gender

DATA_PATH = "data/"

movies = pd.read_csv(DATA_PATH + "movies.csv")
# ratings = pd.read_csv(DATA_PATH + "ratings.csv")

print("Nombre de films :", len(movies))
# print("Nombre de notes : ", len(ratings))

# Ignore les films sans genres
movies = movies[
    movies["genres"].notna() & (movies["genres"] != "(no genres listed)")
]

print("Nombre de films avec genre :", len(movies))

movie_per_gender(movies)
