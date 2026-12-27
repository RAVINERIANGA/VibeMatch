# VibeMatch

A Spotify Music Recommendation & Mood-Clustering Engine.

## Phase 1: Reading Data

Loads and explores the four Spotify CSV datasets, inspects schemas and sample rows, and derives a `decade` column in the main dataset using `apply()` with a lambda function.


## Phase 2: Exploratory Data Analysis (EDA)

Visualizes track distributions by decade, sound feature and loudness trends over time, top 10 genres by popularity, genre and artist word clouds, and top 10 most prolific vs. most popular artists, concluding with key data insights for VibeMatch.



## Phase 3: Clustering

Applies `StandardScaler` + `KMeans` pipelines to cluster Spotify genres (`k=12`) and songs (`k=25`), then visualizes the clusters interactively using **t-SNE** (genres) and **PCA** (songs).


## Phase 4: Recommendation System

Builds a content-based Spotify recommender using **Spotipy** (with Kaggle Secrets / environment-variable credential loading and local-dataset fallback), computing mean standardized audio-feature vectors and returning nearest neighbors via cosine distance.

