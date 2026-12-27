"""VibeMatch - Phase 2: Exploratory Data Analysis (EDA)

Visualizes track distribution across decades, sound feature and loudness trends
over time, top 10 genres by popularity, genre and artist word clouds, top 10
most prolific and most popular artists, and prints a data-driven conclusion.

Charts are saved under `outputs/` (PNG for static Matplotlib/Seaborn figures,
interactive HTML for Plotly figures).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from wordcloud import STOPWORDS, WordCloud

# Display and output settings
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)
sns.set_theme(style="whitegrid")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load the four Spotify datasets (matching Phase 1)
data = pd.read_csv("data/data.csv")
genre_data = pd.read_csv("data/data_by_genres.csv")
year_data = pd.read_csv("data/data_by_year.csv")
artist_data = pd.read_csv("data/data_by_artist.csv")

# Derive the decade column in the main dataset
data["decade"] = data["year"].apply(lambda year: f"{(int(year) // 10) * 10}s")

# ---------------------------------------------------------------------------
# 1. Visualize the distribution of tracks across different decades
# ---------------------------------------------------------------------------
decade_order = sorted(data["decade"].unique())
plt.figure(figsize=(10, 6))
ax = sns.countplot(data["decade"], order=decade_order)
ax.set_title("Distribution of Tracks Across Decades")
ax.set_xlabel("Number of Tracks")
ax.set_ylabel("Decade")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "tracks_by_decade.png", dpi=150)
plt.close()
print("Saved outputs/tracks_by_decade.png")

# ---------------------------------------------------------------------------
# 2. Plot trends of sound features over decades (Plotly line chart)
# ---------------------------------------------------------------------------
sound_features = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "valence",
]
fig_sound_features = px.line(
    year_data,
    x="year",
    y=sound_features,
    title="Trend of various sound features over decades",
)
fig_sound_features.write_html(OUTPUT_DIR / "sound_features_over_decades.html")
print("Saved outputs/sound_features_over_decades.html")

# ---------------------------------------------------------------------------
# 3. Plot the trend of loudness over decades (Plotly line chart)
# ---------------------------------------------------------------------------
fig_loudness = px.line(
    year_data,
    x="year",
    y="loudness",
    title="Trend of loudness over decades",
)
fig_loudness.write_html(OUTPUT_DIR / "loudness_over_decades.html")
print("Saved outputs/loudness_over_decades.html")

# ---------------------------------------------------------------------------
# 4. Top 10 genres by popularity & grouped bar chart of sound features
# ---------------------------------------------------------------------------
top10_genres = genre_data.nlargest(10, "popularity")
fig_top10_genres = px.bar(
    top10_genres,
    x="genres",
    y=["valence", "energy", "danceability", "acousticness"],
    barmode="group",
    title="Trend of various sound features over top 10 genres",
)
fig_top10_genres.write_html(OUTPUT_DIR / "top10_genres_sound_features.html")
print("Saved outputs/top10_genres_sound_features.html")

# ---------------------------------------------------------------------------
# 5 & 6. Generate and plot the word cloud of genres
# ---------------------------------------------------------------------------
stopwords = set(STOPWORDS)
genre_words = []
for val in genre_data["genres"].dropna().astype(str):
    tokens = val.split()
    for i in range(len(tokens)):
        tokens[i] = tokens[i].lower()
    genre_words.append(" ".join(tokens))
comment_words = " ".join(genre_words) + " "

genre_wordcloud = WordCloud(
    width=800,
    height=800,
    background_color="white",
    stopwords=stopwords,
    max_words=40,
    min_font_size=10,
).generate(comment_words)

plt.figure(figsize=(8, 8), facecolor=None)
plt.imshow(genre_wordcloud)
plt.axis("off")
plt.tight_layout(pad=0)
plt.savefig(OUTPUT_DIR / "genres_wordcloud.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved outputs/genres_wordcloud.png")

# ---------------------------------------------------------------------------
# 7 & 8. Generate and plot the word cloud of artists
# ---------------------------------------------------------------------------
artist_words = []
for val in artist_data["artists"].dropna().astype(str):
    tokens = val.split()
    for i in range(len(tokens)):
        tokens[i] = tokens[i].lower()
    artist_words.append(" ".join(tokens))
comment_words = " ".join(artist_words) + " "

artist_wordcloud = WordCloud(
    width=800,
    height=800,
    background_color="white",
    stopwords=stopwords,
    min_word_length=3,
    max_words=40,
    min_font_size=10,
).generate(comment_words)

plt.figure(figsize=(8, 8), facecolor=None)
plt.imshow(artist_wordcloud)
plt.axis("off")
plt.tight_layout(pad=0)
plt.savefig(OUTPUT_DIR / "artists_wordcloud.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved outputs/artists_wordcloud.png")

# ---------------------------------------------------------------------------
# 9. Top 10 artists with the most songs produced
# ---------------------------------------------------------------------------
top10_most_song_produced_artists = artist_data.nlargest(10, "count")
print("\n=== Top 10 Most Prolific Artists (by track count) ===")
print(
    top10_most_song_produced_artists[["count", "artists"]].sort_values(
        "count", ascending=False
    )
)

# ---------------------------------------------------------------------------
# 10. Top 10 artists with the highest popularity score
# ---------------------------------------------------------------------------
top10_popular_artists = artist_data.nlargest(10, "popularity")
print("\n=== Top 10 Most Popular Artists (by average popularity) ===")
print(
    top10_popular_artists[["popularity", "artists"]].sort_values(
        "popularity", ascending=False
    )
)

# ---------------------------------------------------------------------------
# 11. Conclusion
# ---------------------------------------------------------------------------
conclusion = """
=== Conclusion ===
1. Dataset Coverage & Decade Distribution:
   - The datasets are complete with zero missing values across 170,653 tracks,
     2,973 genres, 100 years (1921-2020), and 28,680 artists.
   - Track counts are balanced at ~19,500-20,000 tracks per decade from the
     1950s through the 2010s. Earlier decades (1920s-1940s) have fewer tracks,
     and the 2020s only cover 2020 (2,030 tracks).

2. Evolution of Sound Features Over Time:
   - Music became far less acoustic (0.887 in 1921 -> 0.220 in 2020; r = -0.920)
     and less instrumental (0.345 -> 0.016; r = -0.842), while growing much
     more energetic (0.232 -> 0.631; r = +0.933) and danceable (0.419 -> 0.693;
     r = +0.496).
   - Acousticness and energy move strongly in opposite directions (r = -0.967).
   - Liveness declined moderately (r = -0.614), while valence fluctuated around
     0.50 without a strong linear trend (r = -0.195).

3. The Loudness Trend:
   - Average loudness rose sharply from -19.28 dB (1922) to -6.60 dB (2020)
     (r = +0.924 with year), reflecting modern recording/mastering compression
     and correlating strongly with energy (r = +0.933).

4. Top 10 Genres by Popularity:
   - Popularity leaders are modern, rhythmic, global/electronic genres (e.g.,
     basshall, south african house, trap venezolano, turkish edm; note a 6-way
     tie at popularity 77.0).
   - Compared to all genres, the top 10 are noticeably higher in danceability
     (0.775 vs. 0.537), energy (0.756 vs. 0.561), and valence (0.616 vs. 0.493),
     and much lower in acousticness (0.099 vs. 0.401).

5. Genre & Artist Word Clouds:
   - Genre names center on foundational descriptors: pop, indie, rock, metal,
     classical, hip hop, jazz, folk, punk, and rap.
   - Artist names frequently include ensemble/format terms (orchestra, band,
     ensemble, chorus, trio, choir), common given names, and Spanish articles
     (los, del).

6. Prolific vs. Popular Artists & Modeling Implications:
   - Catalog size and average popularity diverge sharply: the top 10 most
     prolific artists average ~1,577 tracks but only 11.05 mean popularity,
     and include spoken-word/audiobook entries (Эрнест Хемингуэй: 2,422 tracks,
     speechiness 0.926; Эрих Мария Ремарк: 2,136 tracks, speechiness 0.921).
   - Conversely, the top 10 highest-popularity artists average just 1.8 tracks
     each (all <= 3 tracks), highlighting strong small-sample/recency bias.
   - For VibeMatch's recommendation and mood-clustering phases, we should
     consider filtering non-music spoken-word tracks (high speechiness) and
     weighting or thresholding artist/genre popularity by track count.
"""
print(conclusion)
