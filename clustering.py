"""VibeMatch - Phase 3: Clustering

Applies K-Means clustering (with StandardScaler pipelines) to group similar
genres (12 clusters) and songs (25 clusters), then visualizes the resulting
clusters with t-SNE (genres) and PCA (songs).

Outputs are saved under `outputs/`:
- genre_clusters_tsne.html (interactive Plotly scatter with genre hover info)
- genre_clusters_tsne.png  (static preview image)
- song_clusters_pca.html   (interactive Plotly scatter with song hover info)
- song_clusters_pca.png    (static preview image)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# High-contrast 25-color palette (avoids pale/near-white markers on white background)
CLUSTER_PALETTE = px.colors.qualitative.Dark24 + ["#17BECF"]

# Load the Spotify datasets
genre_data = pd.read_csv("data/data_by_genres.csv")
data = pd.read_csv("data/data.csv")

# ---------------------------------------------------------------------------
# 1. K-Means clustering on genre data (12 clusters)
# ---------------------------------------------------------------------------
print("=== 1. Genre Clustering (K-Means, n_clusters=12) ===")
genre_features = genre_data.select_dtypes(np.number)
print(f"Clustering {len(genre_data)} genres on {genre_features.shape[1]} numeric features:")
print(list(genre_features.columns))

genre_cluster_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=12, random_state=42, n_init=10)),
    ]
)
genre_cluster_pipeline.fit(genre_features)
genre_data["cluster"] = genre_cluster_pipeline.predict(genre_features)

genre_scaled = genre_cluster_pipeline.named_steps["scaler"].transform(genre_features)
genre_inertia = genre_cluster_pipeline.named_steps["kmeans"].inertia_
genre_sil = silhouette_score(genre_scaled, genre_data["cluster"])
print(f"Genre K-Means inertia: {genre_inertia:.2f}")
print(f"Genre silhouette score: {genre_sil:.4f}")
print("\nGenre counts per cluster:")
print(genre_data["cluster"].value_counts().sort_index())

print("\nGenre cluster profiles (mean key features + top 3 genres by popularity):")
genre_profile_cols = ["popularity", "acousticness", "danceability", "energy", "valence", "instrumentalness", "loudness"]
for cluster_id, group in genre_data.groupby("cluster"):
    top_names = ", ".join(group.nlargest(3, "popularity")["genres"].tolist())
    means = group[genre_profile_cols].mean()
    print(
        f"  Cluster {cluster_id:2d} (n={len(group):3d}): "
        f"pop={means['popularity']:4.1f}, acous={means['acousticness']:.2f}, "
        f"dance={means['danceability']:.2f}, energy={means['energy']:.2f}, "
        f"val={means['valence']:.2f}, instr={means['instrumentalness']:.2f}, "
        f"loud={means['loudness']:6.2f} | e.g. {top_names}"
    )

# ---------------------------------------------------------------------------
# 2. Visualize genre clusters using t-SNE
# ---------------------------------------------------------------------------
print("\n=== 2. Visualizing Genre Clusters with t-SNE ===")
tsne_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("tsne", TSNE(n_components=2, random_state=42, verbose=0)),
    ]
)
genre_embedding = tsne_pipeline.fit_transform(genre_features)

tsne_df = pd.DataFrame(genre_embedding, columns=["x", "y"])
tsne_df["genres"] = genre_data["genres"].values
tsne_df["cluster"] = genre_data["cluster"].astype(str).values
tsne_df["popularity"] = genre_data["popularity"].values
tsne_df["energy"] = genre_data["energy"].round(3).values
tsne_df["danceability"] = genre_data["danceability"].round(3).values
tsne_df["acousticness"] = genre_data["acousticness"].round(3).values

fig_genre = px.scatter(
    tsne_df,
    x="x",
    y="y",
    color="cluster",
    hover_data=["genres", "popularity", "energy", "danceability", "acousticness"],
    category_orders={"cluster": [str(i) for i in range(12)]},
    color_discrete_sequence=CLUSTER_PALETTE,
    title="Genre Clusters (K-Means, k=12) Visualized with t-SNE",
)
fig_genre.update_traces(marker=dict(size=6, opacity=0.8))
fig_genre.write_html(OUTPUT_DIR / "genre_clusters_tsne.html")
print("Saved outputs/genre_clusters_tsne.html")

# Static PNG preview for quick visual inspection
plt.figure(figsize=(10, 7))
for i in range(12):
    mask = genre_data["cluster"] == i
    plt.scatter(
        genre_embedding[mask, 0],
        genre_embedding[mask, 1],
        s=14,
        alpha=0.75,
        label=f"Cluster {i}",
        color=CLUSTER_PALETTE[i],
    )
plt.title("Genre Clusters (K-Means, k=12) — t-SNE Projection")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=2, fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "genre_clusters_tsne.png", dpi=150)
plt.close()
print("Saved outputs/genre_clusters_tsne.png")

# ---------------------------------------------------------------------------
# 3. K-Means clustering on song data (25 clusters)
# ---------------------------------------------------------------------------
print("\n=== 3. Song Clustering (K-Means, n_clusters=25) ===")
song_features = data.select_dtypes(np.number)
print(f"Clustering {len(data)} songs on {song_features.shape[1]} numeric features:")
print(list(song_features.columns))

song_cluster_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=25, random_state=42, n_init=10)),
    ]
)
song_cluster_pipeline.fit(song_features)
data["cluster_label"] = song_cluster_pipeline.predict(song_features)

song_scaled = song_cluster_pipeline.named_steps["scaler"].transform(song_features)
song_inertia = song_cluster_pipeline.named_steps["kmeans"].inertia_
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(data), size=10000, replace=False)
song_sil_sample = silhouette_score(
    song_scaled[sample_idx], data["cluster_label"].values[sample_idx]
)
print(f"Song K-Means inertia: {song_inertia:.2f}")
print(f"Song silhouette score (10,000-track sample): {song_sil_sample:.4f}")
print("\nSong counts per cluster:")
print(data["cluster_label"].value_counts().sort_index())

# ---------------------------------------------------------------------------
# 4. Visualize song clusters using PCA
# ---------------------------------------------------------------------------
print("\n=== 4. Visualizing Song Clusters with PCA ===")
pca_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2)),
    ]
)
song_embedding = pca_pipeline.fit_transform(song_features)
explained_var = pca_pipeline.named_steps["pca"].explained_variance_ratio_
print(
    f"PCA explained variance ratio: PC1={explained_var[0]:.4f}, "
    f"PC2={explained_var[1]:.4f}, total={explained_var.sum():.4f}"
)

pca_df = pd.DataFrame(song_embedding, columns=["x", "y"])
pca_df["name"] = data["name"].values
pca_df["artists"] = data["artists"].values
pca_df["year"] = data["year"].values
pca_df["popularity"] = data["popularity"].values
pca_df["cluster_label"] = data["cluster_label"].astype(str).values

fig_song = px.scatter(
    pca_df,
    x="x",
    y="y",
    color="cluster_label",
    hover_data=["name", "artists", "year", "popularity"],
    category_orders={"cluster_label": [str(i) for i in range(25)]},
    color_discrete_sequence=CLUSTER_PALETTE,
    render_mode="webgl",
    title="Song Clusters (K-Means, k=25) Visualized with PCA",
)
fig_song.update_traces(marker=dict(size=3, opacity=0.45))
fig_song.write_html(OUTPUT_DIR / "song_clusters_pca.html")
print("Saved outputs/song_clusters_pca.html")

# Static PNG preview for quick visual inspection
plt.figure(figsize=(11, 7))
for i in range(25):
    mask = data["cluster_label"] == i
    plt.scatter(
        song_embedding[mask, 0],
        song_embedding[mask, 1],
        s=2,
        alpha=0.25,
        label=f"C{i}",
        color=CLUSTER_PALETTE[i],
        rasterized=True,
    )
plt.title(
    f"Song Clusters (K-Means, k=25) — PCA Projection "
    f"({explained_var.sum() * 100:.1f}% variance explained)"
)
plt.xlabel(f"PC1 ({explained_var[0] * 100:.1f}%)")
plt.ylabel(f"PC2 ({explained_var[1] * 100:.1f}%)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", ncol=2, markerscale=5, fontsize=8)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "song_clusters_pca.png", dpi=150)
plt.close()
print("Saved outputs/song_clusters_pca.png")
