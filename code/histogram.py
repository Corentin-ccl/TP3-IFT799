import pandas as pd
import matplotlib.pyplot as plt

def plot_movie_per_gender(movies: pd.DataFrame, show: bool = True) -> None:
    count_genres = movies["genres"].str.split("|").explode().value_counts()

    count_genres.plot(kind="bar", title="Nombre de films par genre")
    plt.xlabel("Genres")
    plt.ylabel("Nombre de films")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("output/movie_per_gender.png")

    if show:
        plt.show()