# VibeMatch

A Spotify Music Recommendation & Mood-Clustering Engine.

## Phase 1: Reading Data

Loads and explores the four Spotify CSV datasets, inspects schemas and sample rows, and derives a `decade` column in the main dataset using `apply()` with a lambda function.

### Files

- `reading_data.py` — Standalone Python script for Phase 1 data loading and exploration.
- `reading_data.ipynb` — Jupyter notebook version of Phase 1.
- `data/` — Expected location for the Spotify CSV datasets:
  - `data.csv`
  - `data_by_genres.csv`
  - `data_by_year.csv`
  - `data_by_artist.csv`

### Running Phase 1

Ensure the Spotify CSV datasets are placed in `data/`, then run:

```bash
python reading_data.py
```

Or open and execute `reading_data.ipynb` in Jupyter / VS Code.

## Phase 2: Exploratory Data Analysis (EDA)

Visualizes track distributions by decade, sound feature and loudness trends over time, top 10 genres by popularity, genre and artist word clouds, and top 10 most prolific vs. most popular artists, concluding with key data insights for VibeMatch.

### Files

- `eda.py` — Standalone Python script for Phase 2 EDA (saves PNG and interactive HTML charts under `outputs/`).
- `eda.ipynb` — Jupyter notebook version of Phase 2.

### Running Phase 2

```bash
python eda.py
```

Or open and execute `eda.ipynb` in Jupyter / VS Code.

## Phase 3: Clustering

Applies `StandardScaler` + `KMeans` pipelines to cluster Spotify genres (`k=12`) and songs (`k=25`), then visualizes the clusters interactively using **t-SNE** (genres) and **PCA** (songs).

### Files

- `clustering.py` — Standalone Python script for Phase 3 clustering (saves interactive HTML plots and static PNG previews under `outputs/`).
- `clustering.ipynb` — Jupyter notebook version of Phase 3.

### Running Phase 3

```bash
python clustering.py
```

Or open and execute `clustering.ipynb` in Jupyter / VS Code.

## Phase 4: Recommendation System

Builds a content-based Spotify recommender using **Spotipy** (with Kaggle Secrets / environment-variable credential loading and local-dataset fallback), computing mean standardized audio-feature vectors and returning nearest neighbors via cosine distance.

### Files

- `recommender.py` — Standalone Python script implementing `find_song`, `get_song_data`, `get_mean_vector`, `flatten_dict_list`, and `recommend_songs`, with test cases across multiple genres and edge cases.
- `recommender.ipynb` — Jupyter notebook version of Phase 4.

### Running Phase 4

Optionally set `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` (or configure them as Kaggle Secrets) for live Spotify API fallback, then run:

```bash
python recommender.py
```

Or open and execute `recommender.ipynb` in Jupyter / VS Code.
