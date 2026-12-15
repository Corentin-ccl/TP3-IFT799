from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def find_best_k(P: pd.DataFrame, k_min: int = 2, k_max: int = 15, random_state: int = 42, sample_size: int | None = None, output_folder: Path = None) -> tuple[int, pd.DataFrame]:
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(P)
        sil = silhouette_score(P, km.labels_, sample_size=sample_size, random_state=random_state)
        rows.append({"k": k, "silhouette": sil, "inertie": km.inertia_})
    scores = pd.DataFrame(rows)
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    return best_k, scores


def plot_silhouette(scores: pd.DataFrame, best_k: int, output_folder: Path, show: bool = False) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(scores["k"], scores["silhouette"], "o-")
    ax1.axvline(best_k, color="red", ls="--", label=f"k optimal = {best_k}")
    ax1.set_title("Coefficient de silhouette selon k")
    ax1.set_xlabel("Nombre de clusters k")
    ax1.set_ylabel("Silhouette moyenne")
    ax1.legend()
    ax2.plot(scores["k"], scores["inertie"], "s-", color="green")
    ax2.axvline(best_k, color="red", ls="--")
    ax2.set_title("Inertie selon k (méthode du coude)")
    ax2.set_xlabel("Nombre de clusters k")
    ax2.set_ylabel("Inertie intra-cluster")
    for ax in (ax1, ax2):
        ax.set_xticks(scores["k"])
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_folder / "silhouette_kmeans.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def cluster_users(P: pd.DataFrame, k: int, random_state: int = 42) -> tuple[pd.Series, pd.DataFrame]:
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(P)
    labels = pd.Series(km.labels_, index=P.index, name="cluster")
    centroids = pd.DataFrame(km.cluster_centers_, columns=P.columns)
    centroids.index.name = "cluster"
    return labels, centroids

def plot_clusters_2d(P: pd.DataFrame, labels: pd.Series, centroids: pd.DataFrame, output_folder: Path, show: bool = False) -> None:
    
    pca = PCA(n_components=2, random_state=42).fit(P)
    points = pca.transform(P)
    centers = pca.transform(centroids)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    for c in sorted(labels.unique()):
        mask = (labels == c).to_numpy()
        ax.scatter(points[mask, 0], points[mask, 1], s=4, alpha=0.4,
                   label=f"Cluster {c} ({mask.sum()} utilisateurs)")
    ax.scatter(centers[:, 0], centers[:, 1], c="black", marker="X", s=200, label="Centroïdes")

    scale = np.abs(points).max() * 0.8
    loadings = pca.components_.T
    top = np.argsort(-np.linalg.norm(loadings, axis=1))[:6]
    for i in top:
        ax.arrow(0, 0, loadings[i, 0] * scale, loadings[i, 1] * scale,
                 color="gray", width=0.002, head_width=0.02, alpha=0.8)
        ax.text(loadings[i, 0] * scale * 1.1, loadings[i, 1] * scale * 1.1, P.columns[i],
                color="dimgray", fontsize=9, ha="center")

    ax.set_xlabel(f"Composante principale 1 ({var[0]:.1f} % de la variance)")
    ax.set_ylabel(f"Composante principale 2 ({var[1]:.1f} % de la variance)")
    ax.set_title("Clusters d'utilisateurs projetés en 2D (ACP des profils)")
    legend = ax.legend()
    handles = getattr(legend, "legend_handles", None) or legend.legendHandles
    for h in handles[:-1]:
        h.set_sizes([40])
        h.set_alpha(1)
    handles[-1].set_sizes([80])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_folder / "clusters_2d.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)

def predict(train: pd.DataFrame, test: pd.DataFrame, C: pd.DataFrame, labels: pd.Series, lam: float) -> np.ndarray:
    mean_u = train["rating"].groupby(train["userId"]).mean()
    dev = (train["rating"] - train["userId"].map(mean_u)).to_numpy()
    users = train["userId"].to_numpy()
    X = C.loc[train["movieId"]].to_numpy(np.float32)

    # Profil centré de chaque utilisateur, par genre : somme des écarts et nombre de films
    S_u = pd.DataFrame(X * dev[:, None], columns=C.columns).groupby(users).sum()
    N_u = pd.DataFrame(X, columns=C.columns).groupby(users).sum()

    # Profil du cluster : écart moyen de tous ses membres pour chaque genre
    A_c = (S_u.groupby(labels).sum() / N_u.groupby(labels).sum()).fillna(0)

    # Profil de l'utilisateur complété par celui de son cluster
    prior = A_c.loc[labels.loc[S_u.index]].to_numpy()
    A_u = (S_u + lam * prior) / (N_u + lam).replace(0, np.nan)
    A_u = A_u.fillna(0)

    # r_ui = moyenne de u + moyenne de ses affinités sur les genres du film i
    x_i = C.reindex(test["movieId"]).fillna(0).to_numpy()
    a_u = A_u.reindex(test["userId"]).to_numpy()
    pred = test["userId"].map(mean_u).to_numpy() + (x_i * a_u).sum(axis=1) / x_i.sum(axis=1)
    return np.clip(np.nan_to_num(pred, nan=train["rating"].mean()), 1, 5)


def errors(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"MAE": np.mean(np.abs(y - pred)), "RMSE": np.sqrt(np.mean((y - pred) ** 2))}


def run_content_based(train, test, C, P, lams=(0, 1, 5, 20, 100), output_folder=None) -> pd.DataFrame:
    best_k, scores = find_best_k(P, k_min=2, k_max=15)
    labels, centroids = cluster_users(P, best_k)
    if output_folder:
        plot_silhouette(scores, best_k, output_folder)
        plot_clusters_2d(P, labels, centroids, output_folder)

    y = test["rating"].to_numpy(float)
    baseline = test["userId"].map(train["rating"].groupby(train["userId"]).mean()).fillna(train["rating"].mean())
    rows = [{"systeme": "Référence : moyenne de l'utilisateur", "lambda": None, **errors(y, baseline.to_numpy())}]
    for lam in lams:
        name = "Contenu sans clustering" if lam == 0 else f"Contenu + cluster (k={best_k})"
        rows.append({"systeme": name, "lambda": lam, **errors(y, predict(train, test, C, labels, lam))})
    
    results = pd.DataFrame(rows)
    ax = results.set_index("systeme")[["MAE", "RMSE"]].plot(marker="o")
    ax.set_ylabel("Erreur")
    ax.grid(alpha=0.3)
    fig = ax.get_figure()

    if output_folder:
        results.to_csv(output_folder / "results.csv", index=False)
        fig.savefig(output_folder / "results.png", dpi=150)
    print(results.to_string(index=False, float_format="%.4f"))
        
    return results
