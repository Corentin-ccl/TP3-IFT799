import pandas as pd


def build_content_matrix(movies: pd.DataFrame) -> pd.DataFrame:
    C = movies.set_index("movieId")["genres"].str.get_dummies(sep="|")
    return C


def build_user_profile(ratings_train: pd.DataFrame, C: pd.DataFrame, norm: str | None = "l2") -> pd.DataFrame:
    genres = C.columns

    df = ratings_train.drop("timestamp", axis=1).merge(C, left_on="movieId", right_index=True)

    df[genres] = df[genres].multiply(df["rating"], axis=0)

    P = df.groupby("userId")[genres].sum()

    if norm == "l2":
        P = P.div(P.pow(2).sum(axis=1).pow(0.5), axis=0)
    elif norm == "l1":
        P = P.div(P.sum(axis=1), axis=0)

    return P

