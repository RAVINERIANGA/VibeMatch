"""VibeMatch - Phase 1: Reading Data

Reads the four Spotify datasets, explores their schemas and sample rows,
and creates a `decade` column in `data` using `apply()` with a lambda function.
"""

import pandas as pd

# Display options for readable terminal output
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

# 1. Read the main dataset and assign it to `data`
data = pd.read_csv("data/data.csv")

# 2. Read the genre dataset and assign it to `genre_data`
genre_data = pd.read_csv("data/data_by_genres.csv")

# 3. Read the year dataset and assign it to `year_data`
year_data = pd.read_csv("data/data_by_year.csv")

# 4. Read the artist dataset and assign it to `artist_data`
artist_data = pd.read_csv("data/data_by_artist.csv")

# 5. Display the first two rows of each dataset using head()
print("=== 1. Main Dataset: data.head(2) ===")
print(data.head(2))

print("\n=== 2. Genre Dataset: genre_data.head(2) ===")
print(genre_data.head(2))

print("\n=== 3. Year Dataset: year_data.head(2) ===")
print(year_data.head(2))

print("\n=== 4. Artist Dataset: artist_data.head(2) ===")
print(artist_data.head(2))

# 6. Retrieve information about `data` and `genre_data` using info()
print("\n=== 5. Main Dataset Info: data.info() ===")
data.info()

print("\n=== 6. Genre Dataset Info: genre_data.info() ===")
genre_data.info()

# 7. Create a `decade` column in `data` using apply() and a lambda function
data["decade"] = data["year"].apply(lambda year: f"{(int(year) // 10) * 10}s")

print("\n=== 7. Decade Column Check ===")
print(data[["name", "year", "decade"]].head(5))
print("\nTrack counts per decade:")
print(data["decade"].value_counts().sort_index())
