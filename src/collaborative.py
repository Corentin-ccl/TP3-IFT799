import pandas as pd
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix


class UserBasedCF:
    def __init__(self, k: int = 30, min_common: int = 5):
        self.k = k
        self.min_common = min_common

    def fit(self, ratings_train: pd.DataFrame) -> "UserBasedCF":
        self.global_mean = float(ratings_train["rating"].mean())

        u_idx, user_ids = pd.factorize(ratings_train["userId"])
        m_idx, movie_ids = pd.factorize(ratings_train["movieId"])
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
        self.movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}

        means = ratings_train.groupby("userId")["rating"].mean()
        self.user_means = means.reindex(user_ids).to_numpy(dtype=np.float32)

        ratings = ratings_train["rating"].to_numpy(dtype=np.float32)
        centered = ratings - self.user_means[u_idx]

        shape = (len(user_ids), len(movie_ids))

        self.R_csc = csc_matrix((ratings, (u_idx, m_idx)), shape=shape)

        self.D_csr = csr_matrix((centered, (u_idx, m_idx)), shape=shape)
        self.M_csr = csr_matrix((np.ones_like(ratings), (u_idx, m_idx)), shape=shape)

        self.D_T = self.D_csr.T.tocsr()
        self.D2_T = self.D_T.power(2)
        self.M_T = self.M_csr.T.tocsr()

        return self

    def compute_user_similarities(self, user_idx: int) -> pd.DataFrame:
        d_u = self.D_csr.getrow(user_idx)
        d2_u = d_u.power(2)
        m_u = self.M_csr.getrow(user_idx)

        num = (d_u @ self.D_T).toarray().ravel()
        sum_sq_u = (d2_u @ self.M_T).toarray().ravel()
        sum_sq_v = (m_u @ self.D2_T).toarray().ravel()
        common = (m_u @ self.M_T).toarray().ravel()

        denom = np.sqrt(sum_sq_u * sum_sq_v)

        sims = np.where((denom > 0) & (common >= self.min_common), num / denom, np.nan)
        sims = np.clip(sims, -1.0, 1.0)
        sims[user_idx] = np.nan

        return sims

    def predict_for_movie(self, user_mean: float, sims_u: np.ndarray, movie_idx: int) -> tuple[float, bool]:
        start = self.R_csc.indptr[movie_idx]
        end = self.R_csc.indptr[movie_idx + 1]
        raters = self.R_csc.indices[start:end]
        raw_ratings = self.R_csc.data[start:end]

        rater_sims = sims_u[raters]
        valid = rater_sims > 0
        if not np.any(valid):
            return user_mean, True

        sims = rater_sims[valid]
        gaps = raw_ratings[valid] - self.user_means[raters[valid]]

        if len(sims) > self.k:
            top_k_idx = np.argpartition(sims, -self.k)[-self.k:]
            sims = sims[top_k_idx]
            gaps = gaps[top_k_idx]

        pred = user_mean + (sims @ gaps) / sims.sum()
        pred = float(np.clip(pred, 1.0, 5.0))

        return pred, False

    def predict(self, ratings_test: pd.DataFrame, verbose: bool = False) -> np.ndarray:
        preds = np.empty(len(ratings_test), dtype=np.float32)
        n_fallback = 0

        test_reset = ratings_test[["userId", "movieId"]].reset_index(drop=True)
        grouped = test_reset.groupby("userId", sort=False)
        n_users_test = grouped.ngroups

        for step, (user_id, group) in enumerate(grouped, start=1):
            positions = group.index.to_numpy()
            movie_ids = group["movieId"].to_numpy()

            if user_id not in self.user_to_idx:
                preds[positions] = self.global_mean
                n_fallback += len(positions)
                continue

            user_idx = self.user_to_idx[user_id]
            user_mean = self.user_means[user_idx]
            sims_u = self.compute_user_similarities(user_idx)

            for pos, movie_id in zip(positions, movie_ids):
                if movie_id not in self.movie_to_idx:
                    preds[pos] = user_mean
                    n_fallback += 1
                    continue

                movie_idx = self.movie_to_idx[movie_id]
                pred, fallback = self.predict_for_movie(user_mean, sims_u, movie_idx)
                preds[pos] = pred
                if fallback:
                    n_fallback += 1

            if verbose:
                if step % 100 == 0 or step == n_users_test:
                    print(f"{step}/{n_users_test} users")

        self.fallback_rate = n_fallback / len(ratings_test) if len(ratings_test) > 0 else 0.0
        return preds