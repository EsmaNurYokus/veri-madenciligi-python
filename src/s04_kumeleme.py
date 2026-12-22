"""Bolum 11: K-Means ve hiyerarsik kumeleme (Elbow, silhouette, dendrogram) - Iris verisi."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from common import OUT, RANDOM_STATE, save_text


def main():
    iris = load_iris(as_frame=True)
    X = StandardScaler().fit_transform(iris.data)
    y = iris.target.values

    # --- Elbow yontemi + silhouette
    ks = range(2, 10)
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(ks), inertia, marker="o")
    axes[0].set(title="Elbow yontemi", xlabel="k", ylabel="WCSS (inertia)")
    axes[1].plot(list(ks), sil, marker="o", color="green")
    axes[1].set(title="Silhouette skoru", xlabel="k", ylabel="skor")
    plt.tight_layout()
    plt.savefig(OUT / "04_elbow_silhouette.png", dpi=120)
    plt.close()

    best_k = list(ks)[int(np.argmax(sil))]
    lines = ["== Kumeleme (Iris, standartlastirilmis) ==",
             "Silhouette skorlari: " + ", ".join(f"k={k}: {s:.3f}" for k, s in zip(ks, sil)),
             f"Silhouette'e gore en iyi k = {best_k} "
             "(Iris'te gercek tur sayisi 3; k=2 iki turun cakismasi nedeniyle one cikabilir)", ""]

    # --- k=3 K-Means ve hiyerarsik kumeleme
    km3 = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE).fit(X)
    hc3 = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)
    lines += [f"K-Means (k=3):       ARI={adjusted_rand_score(y, km3.labels_):.3f} "
              f"silhouette={silhouette_score(X, km3.labels_):.3f}",
              f"Hiyerarsik (ward):   ARI={adjusted_rand_score(y, hc3.labels_):.3f} "
              f"silhouette={silhouette_score(X, hc3.labels_):.3f}", "",
              "Kume x gercek tur capraz tablosu (K-Means):",
              pd.crosstab(km3.labels_, iris.target_names[y],
                          rownames=["kume"], colnames=["tur"]).to_string()]

    # --- PCA ile 2B gorsellestirme
    p = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    Z = p.transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(Z[:, 0], Z[:, 1], c=y, cmap="viridis", s=25)
    axes[0].set_title("Gercek turler (PCA)")
    axes[1].scatter(Z[:, 0], Z[:, 1], c=km3.labels_, cmap="viridis", s=25)
    c = p.transform(km3.cluster_centers_)
    axes[1].scatter(c[:, 0], c[:, 1], marker="X", s=200, c="red", label="merkez")
    axes[1].set_title("K-Means kumeleri (k=3)")
    axes[1].legend()
    for ax in axes:
        ax.set(xlabel=f"PC1 (%{p.explained_variance_ratio_[0]*100:.0f})",
               ylabel=f"PC2 (%{p.explained_variance_ratio_[1]*100:.0f})")
    plt.tight_layout()
    plt.savefig(OUT / "04_kmeans_pca.png", dpi=120)
    plt.close()

    # --- Dendrogram
    plt.figure(figsize=(10, 5))
    dendrogram(linkage(X, method="ward"), truncate_mode="lastp", p=20)
    plt.title("Hiyerarsik kumeleme dendrogrami (ward)")
    plt.xlabel("kume (parantez icinde: ornek sayisi)")
    plt.tight_layout()
    plt.savefig(OUT / "04_dendrogram.png", dpi=120)
    plt.close()

    save_text("04_kumeleme.txt", "\n".join(lines))


if __name__ == "__main__":
    main()
