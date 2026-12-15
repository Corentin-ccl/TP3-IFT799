import pandas as pd
import numpy as np


class UserBasedCF:
    def __init__(self, k: int = 30, min_common: int = 5):
        self.k = k
        self.min_common = min_common

    def fit(self, ratings_train: pd.DataFrame) -> "UserBasedCF":
        self.global_mean = float(ratings_train["rating"].mean())

        R = ratings_train.pivot(index="userId", columns="movieId", values="rating")
        self.user_means = R.mean(axis=1)
        self.R_centered = R.sub(self.user_means, axis=0)

        D = self.R_centered.fillna(0)
        M = R.notna().astype(float)

        # Pearson
        num = D @ D.T
        sum_sq = (D ** 2) @ M.T
        denom = np.sqrt(sum_sq * sum_sq.T)

        common_counts = M @ M.T

        sim = num / denom.replace(0, np.nan)
        sim = sim.where(common_counts >= self.min_common)
        self.sim_matrix = sim.clip(-1, 1)
        np.fill_diagonal(self.sim_matrix.to_numpy(), np.nan)

        return self


    def predict_one(self, user_id: int, movie_id: int) -> tuple[float, bool]:
        if user_id not in self.sim_matrix.index:
            return self.global_mean, True
        if movie_id not in self.R_centered.columns:
            return float(self.user_means[user_id]), True

        movie_ratings = self.R_centered[movie_id].dropna()

        sims = self.sim_matrix.loc[user_id, movie_ratings.index].drop(user_id, errors="ignore")
        sims = sims[sims > 0].nlargest(self.k)

        if sims.empty:
            return float(self.user_means[user_id]), True

        gap = movie_ratings[sims.index]
        pred = self.user_means[user_id] + (sims @ gap) / sims.sum()
        pred = float(np.clip(pred, 1.0, 5.0))
        return pred, False


    def predict(self, ratings_test: pd.DataFrame) -> np.ndarray:
        preds = []
        n_fallback = 0

        for _, row in ratings_test.iterrows():
            pred, fallback = self.predict_one(row["userId"], row["movieId"])
            preds.append(pred)
            if fallback:
                n_fallback += 1

        self.fallback_rate = n_fallback / len(ratings_test) if len(ratings_test) > 0 else 0
        return np.array(preds)