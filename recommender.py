"""VibeMatch - Phase 4: Content-Based Music Recommendation System

Implements Spotify API lookup (via Spotipy + Kaggle Secrets with local env-var
fallback) and a content-based recommender that finds similar tracks using
standardized audio features and cosine distance.
"""

from collections import defaultdict
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

try:
    from kaggle_secrets import UserSecretsClient
except ImportError:
    UserSecretsClient = None

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

# Numeric feature columns matching Phase 3 clustering
NUMBER_COLS = [
    "valence",
    "year",
    "acousticness",
    "danceability",
    "duration_ms",
    "energy",
    "explicit",
    "instrumentalness",
    "key",
    "liveness",
    "loudness",
    "mode",
    "popularity",
    "speechiness",
    "tempo",
]


# ---------------------------------------------------------------------------
# 3 & 4. Obtain Spotify client credentials and initialize Spotipy client
# ---------------------------------------------------------------------------
def get_spotify_client():
    """Create a Spotipy client from Kaggle Secrets or environment variables."""
    client_id = None
    client_secret = None

    if UserSecretsClient is not None:
        try:
            user_secrets = UserSecretsClient()
            client_id = user_secrets.get_secret("SPOTIFY_CLIENT_ID")
            client_secret = user_secrets.get_secret("SPOTIFY_CLIENT_SECRET")
        except Exception as exc:
            print(f"Warning: Could not load Kaggle secrets ({exc}). Checking env vars.")

    if not client_id:
        client_id = os.getenv("SPOTIFY_CLIENT_ID")
    if not client_secret:
        client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    if not client_id or not client_secret:
        print(
            "Note: SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET not configured. "
            "Live Spotify API fallback is disabled; using local dataset only."
        )
        return None

    return spotipy.Spotify(
        auth_manager=SpotifyClientCredentials(
            client_id=client_id,
            client_secret=client_secret,
        )
    )


sp = get_spotify_client()


# ---------------------------------------------------------------------------
# 5. find_song: Query Spotify API for a track's audio features and metadata
# ---------------------------------------------------------------------------
def find_song(name, year):
    """Fetch song details and audio features from Spotify API, or return None."""
    if sp is None:
        return None

    song_data = defaultdict()
    try:
        results = sp.search(q=f"track: {name} year: {year}", limit=1)
    except Exception as exc:
        print(f"Warning: Spotify search failed for '{name}' ({year}): {exc}")
        return None

    items = results.get("tracks", {}).get("items", [])
    if not items:
        return None

    track = items[0]
    track_id = track["id"]

    try:
        audio_features_list = sp.audio_features(track_id)
    except Exception as exc:
        print(f"Warning: audio_features lookup failed for '{name}' ({year}): {exc}")
        return None

    if not audio_features_list or audio_features_list[0] is None:
        return None

    audio_features = audio_features_list[0]
    song_data["name"] = [name]
    song_data["year"] = [year]
    song_data["explicit"] = [int(track["explicit"])]
    song_data["duration_ms"] = [track["duration_ms"]]
    song_data["popularity"] = [track["popularity"]]

    for key, value in audio_features.items():
        song_data[key] = [value]

    return pd.DataFrame(song_data)


# ---------------------------------------------------------------------------
# 6. get_song_data: Look up song in local dataset or fall back to Spotify API
# ---------------------------------------------------------------------------
def get_song_data(song, spotify_data):
    """Fetch song details from spotify_data, or fall back to find_song()."""
    name = song["name"]
    year = song["year"]

    # Exact match on name and year first
    match = spotify_data[
        (spotify_data["name"] == name) & (spotify_data["year"] == year)
    ]
    if not match.empty:
        return match.iloc[0]

    # Case-insensitive fallback within the local dataset
    match_ci = spotify_data[
        (spotify_data["name"].str.lower() == name.lower())
        & (spotify_data["year"] == year)
    ]
    if not match_ci.empty:
        return match_ci.iloc[0]

    # Fall back to the Spotify Web API if the song is missing locally
    api_df = find_song(name, year)
    if api_df is not None and not api_df.empty:
        return api_df.iloc[0]

    return None


# ---------------------------------------------------------------------------
# 7. get_mean_vector: Compute mean numeric feature vector for a list of songs
# ---------------------------------------------------------------------------
def get_mean_vector(song_list, spotify_data):
    """Calculate the mean vector of numeric audio features for song_list."""
    song_vectors = []

    for song in song_list:
        song_data = get_song_data(song, spotify_data)
        if song_data is None:
            print(
                f"Warning: '{song['name']}' ({song['year']}) does not exist in "
                "Spotify or the local database."
            )
            continue
        song_vector = song_data[NUMBER_COLS].to_numpy(dtype=float)
        song_vectors.append(song_vector)

    if not song_vectors:
        return None

    song_matrix = np.array(song_vectors)
    return np.mean(song_matrix, axis=0)


# ---------------------------------------------------------------------------
# 8. flatten_dict_list: Group a list of dicts into dict of lists
# ---------------------------------------------------------------------------
def flatten_dict_list(dict_list):
    """Flatten a list of dictionaries into a defaultdict of grouped lists."""
    flattened_dict = defaultdict(list)
    for dictionary in dict_list:
        for key, value in dictionary.items():
            flattened_dict[key].append(value)
    return flattened_dict


# ---------------------------------------------------------------------------
# 9. recommend_songs: Recommend similar tracks using scaled cosine distance
# ---------------------------------------------------------------------------
def build_song_pipeline(spotify_data):
    """Fit the StandardScaler + KMeans(25) pipeline on numeric song features."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=25, random_state=42, n_init=10)),
        ]
    )
    pipeline.fit(spotify_data[NUMBER_COLS])
    return pipeline


def recommend_songs(song_list, spotify_data, n_songs=10, song_cluster_pipeline=None):
    """Recommend n_songs similar to song_list based on scaled cosine distance."""
    metadata_cols = ["name", "year", "artists"]
    song_dict = flatten_dict_list(song_list)
    input_names_lower = {name.lower() for name in song_dict["name"]}

    song_center = get_mean_vector(song_list, spotify_data)
    if song_center is None:
        print("No valid seed songs found; returning empty recommendation list.")
        return []

    if song_cluster_pipeline is None:
        song_cluster_pipeline = build_song_pipeline(spotify_data)

    scaler = song_cluster_pipeline.named_steps["scaler"]
    scaled_data = scaler.transform(spotify_data[NUMBER_COLS])
    song_center_df = pd.DataFrame([song_center], columns=NUMBER_COLS)
    scaled_song_center = scaler.transform(song_center_df)

    distances = cdist(scaled_song_center, scaled_data, "cosine")[0]
    sorted_indices = np.argsort(distances)

    rec_indices = []
    for idx in sorted_indices:
        candidate_name = str(spotify_data.iloc[idx]["name"]).lower()
        if candidate_name in input_names_lower:
            continue
        rec_indices.append(idx)
        if len(rec_indices) >= n_songs:
            break

    rec_songs = spotify_data.iloc[rec_indices]
    return rec_songs[metadata_cols].to_dict(orient="records")


# ---------------------------------------------------------------------------
# 10 & 11. Load data, fit pipeline once, and test with diverse song inputs
# ---------------------------------------------------------------------------
def print_recommendations(title, recs):
    print(f"\n=== {title} ===")
    if not recs:
        print("  (no recommendations returned)")
        return
    for rank, song in enumerate(recs, start=1):
        print(f"  {rank:2d}. {song['name']} ({int(song['year'])}) — {song['artists']}")


if __name__ == "__main__":
    data = pd.read_csv("data/data.csv")
    print(f"Loaded data/data.csv: {len(data):,} tracks")

    song_pipeline = build_song_pipeline(data)
    print("Fitted StandardScaler + KMeans(n_clusters=25) pipeline.")

    test_cases = [
        (
            "Test 1: 1990s Rock / Grunge",
            [
                {"name": "Come As You Are", "year": 1991},
                {"name": "Smells Like Teen Spirit", "year": 1991},
            ],
        ),
        (
            "Test 2: 1970s Classic Rock",
            [
                {"name": "Bohemian Rhapsody - Remastered 2011", "year": 1975},
                {"name": "Hotel California - 2013 Remaster", "year": 1976},
            ],
        ),
        (
            "Test 3: Modern Pop",
            [
                {"name": "Blinding Lights", "year": 2020},
                {"name": "Shape of You", "year": 2017},
                {"name": "Levitating", "year": 2020},
            ],
        ),
        (
            "Test 4: Hip-Hop Classics",
            [
                {"name": "Lose Yourself", "year": 2002},
                {"name": "Juicy - 2005 Remaster", "year": 1994},
            ],
        ),
        (
            "Test 5: Edge Case — Mix of Unavailable & Classic Track",
            [
                {"name": "Nonexistent Track XYZ", "year": 2025},
                {"name": "Fly Me To The Moon (In Other Words)", "year": 1962},
            ],
        ),
        (
            "Test 6: Edge Case — Only Unavailable Track",
            [{"name": "Nonexistent Track XYZ", "year": 2025}],
        ),
    ]

    for label, seed_songs in test_cases:
        recommendations = recommend_songs(
            seed_songs,
            data,
            n_songs=5,
            song_cluster_pipeline=song_pipeline,
        )
        print_recommendations(label, recommendations)
