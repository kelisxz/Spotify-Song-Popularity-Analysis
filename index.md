# Does energy drive song popularity, regardless of genre?

**Author:** Kelis Zhao

## Introduction

### General Introduction
Spotify is one of the world’s largest digital music streaming platforms, hosting tens of millions of tracks across hundreds of genres and shaping how listeners discover new music globally.

This dataset captures key musical attributes and commercial performance metrics across a wide cross-section of streaming music, offering information for understanding listener preferences, genre dynamics, and hit-making patterns. It includes a variety of features ranging from low-level acoustic measurements and rhythmic structure to explicit content flags and overall track popularity scores.

In the music industry, the concept of track **energy**, a measure of intensity, speed, and loudness, is often assumed to play a major role in capturing listener attention and driving streaming success. Beyond its immediate impact on the mood of a song, high energy is frequently associated with upbeat playlists, radio airplay, and mainstream appeal. However, different music genres naturally operate at vastly different baseline energy levels and audience sizes.

The central question we are interested in investigating is: **Do tracks with higher `energy` achieve greater listener `popularity` on Spotify, and does this relationship hold within individual music genres, or does `genre` confound it?** We use exploratory data analysis and stratified permutation testing to test the impact of `energy` on `popularity` both overall and within genres, and we subsequently build binary classification models using pre-release audio features to predict whether a song will become a mainstream hit (`popularity >= 70`). Understanding whether audio intensity truly drives popularity—or whether genre is the real underlying factor—helps artists, producers, and playlist curators make more informed creative and strategic decisions.

### Dataset Overview
The dataset contains **114,000 rows** (tracks) across **114 genres**. 

To investigate our research question and build our prediction models, we focus on the following relevant columns:

| Column Name | Description |
| :--- | :--- |
| **`track_id`** | Spotify’s unique identifier for the track, used during cleaning to remove duplicate entries of the same song. |
| **`popularity`** | Spotify popularity score from `0`–`100`, based on total plays and recency (higher = more popular). Used as our outcome variable and binarized (`>= 70`) for classification. |
| **`energy`** | Perceptual intensity and activity (`0`–`1`): fast, loud, noisy tracks score high; classical scores low. |
| **`track_genre`** | Genre of the track, as labeled by Spotify (114 genres total), used to test whether genre explains away the link between energy and popularity. |
| **`danceability`** | How suitable the track is for dancing, based on tempo, rhythm stability, and beat strength (`0`–`1`). |
| **`valence`** | Musical positiveness (`0`–`1`): high values sound happy and cheerful; low values sound sad or angry. |
| **`loudness`** | Overall loudness of the track in decibels (`dB`), typically ranging from `−60` to `0` dB. |
| **`tempo`** | Estimated beats per minute (`BPM`). |
| **`acousticness`** | Confidence that the track is acoustic rather than electronically produced (`0`–`1`). |
| **`instrumentalness`** | Probability that the track contains no vocals: values above `0.5` suggest instrumental content (`0`–`1`). |
| **`speechiness`** | Presence of spoken words (`0`–`1`): values above `0.66` are likely spoken word content; below `0.33` is music. |
| **`liveness`** | Probability that the track was recorded with a live audience (`0`–`1`). |
| **`duration_ms`** | Duration of the track in milliseconds. |
| **`explicit`** | Whether the track contains explicit content (`True` or `False`). |
| **`release_date`** | Release date of the track — format varies (`YYYY-MM-DD`, `YYYY-MM`, or `YYYY`), cleaned during preprocessing to extract release year/era. |

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning
To get our datasets ready for analysis, we cleaned and combined Spotify's track and artist tables through the following steps:

1. **Standardize genre labels and group all "Pop" styles together.**
   - In the raw data, pop music is split into many regional and hybrid tags (such as `pop`, `k-pop`, `j-pop`, `mandopop`, `indie-pop`, and `pop-film`) with inconsistent capitalization and spacing. We cleaned the text formatting and grouped every tag containing the word `"pop"` into a single `"pop"` category so all pop songs could be evaluated together rather than scattered across dozens of small sub-labels.
2. **Remove duplicate songs and focus on 8 distinct music genres.**
   - Because Spotify often features the same song across multiple playlists, identical tracks appear multiple times in the dataset. We kept only one entry per song (retaining its highest popularity score) so popular tracks wouldn't be counted twice and skew our results. We then narrowed the dataset down to 8 contrasting genres—`pop`, `hip-hop`, `r-n-b`, `edm`, `rock`, `alternative`, `jazz`, and `classical`—to compare very different styles of music while keeping in mind mainstream popularity.
3. **Inspect the starting columns and data types.**
   - Before making changes, we checked how each column was stored (such as text, whole numbers, decimals, or true/false values) across both raw files to see which columns needed reformatting before we could analyze or combine them.

   **`music_tracks.csv` Starting Columns:**

   | Column | Data Type | What It Represents |
   | :--- | :--- | :--- |
   | `'track_id'` | Text (`object`) | Unique Spotify ID for each song |
   | `'artists'` | Text (`object`) | Performing artist(s) on the track |
   | `'album_name'` | Text (`object`) | Name of the album |
   | `'track_name'` | Text (`object`) | Title of the song |
   | `'popularity'` | Whole Number (`int64`) | Spotify popularity score (0–100) |
   | `'duration_ms'` | Whole Number (`int64`) | Song length in milliseconds |
   | `'explicit'` | True/False (`bool`) | Whether the song contains explicit lyrics |
   | `'danceability'` | Decimal (`float64`) | How suitable the track is for dancing (0.0–1.0) |
   | `'energy'` | Decimal (`float64`) | Intensity and activity level of the track (0.0–1.0) |
   | `'key'` | Whole Number (`int64`) | Musical key (0–11, or -1 if undetected) |
   | `'loudness'` | Decimal (`float64`) | Overall volume in decibels (dB) |
   | `'mode'` | Whole Number (`int64`) | Major (1) or minor (0) scale |
   | `'speechiness'` | Decimal (`float64`) | Presence of spoken words (0.0–1.0) |
   | `'acousticness'` | Decimal (`float64`) | Likelihood the track is acoustic (0.0–1.0) |
   | `'instrumentalness'` | Decimal (`float64`) | Likelihood the track has no vocals (0.0–1.0) |
   | `'liveness'` | Decimal (`float64`) | Likelihood the track was recorded live (0.0–1.0) |
   | `'valence'` | Decimal (`float64`) | Musical positiveness/cheerfulness (0.0–1.0) |
   | `'tempo'` | Decimal (`float64`) | Speed of the track in beats per minute (BPM) |
   | `'time_signature'` | Whole Number (`int64`) | Estimated beats per measure |
   | `'track_genre'` | Text (`object`) | Assigned music genre |
   | `'release_date'` | Text (`object`) | Date the song was released |

   **`artists.csv` Starting Columns:**

   | Column | Data Type | What It Represents |
   | :--- | :--- | :--- |
   | `'id'` | Text (`object`) | Unique Spotify ID for each artist |
   | `'name'` | Text (`object`) | Artist's display name |
   | `'followers'` | Decimal (`float64`) | Total number of Spotify followers |
   | `'genres'` | Text (`object`) | List of genres associated with the artist |
   | `'popularity'` | Whole Number (`int64`) | Artist's overall popularity score (0–100) |

4. **Replace placeholder error codes with missing values (`NaN`).**
   - When Spotify's audio software cannot detect a song's musical key, it records `-1`. Similarly, when a track has no steady beat (such as ambient music or spoken intros), it records `0` for tempo and time signature. Because `-1` and `0` BPM are error placeholders rather than real musical measurements, we replaced them with missing values (`NaN`) so they wouldn't distort our averages.
5. **Clean up release dates and pull out each song's main artist.**
   - Older songs in the catalog often list only a release year (like `"1998"`) instead of a full calendar date, so we extracted the 4-digit `release_year` as a number for easy comparison. In addition, when a song had multiple featured artists separated by semicolons (like `"David Guetta; Bebe Rexha"`), we extracted the lead artist into a `primary_artist` column so we could match each song to its main artist profile.
6. **Convert artist genre tags from plain text into real lists.**
   - Although the `genres` column in `artists.csv` looks like a list of tags, it is stored as a single block of text. We converted those text strings into proper lists (`artist_genres_parsed`) so we could read and count individual artist tags cleanly.
7. **Combine the track and artist datasets using a left join.**
   - Because the track table lists artists by name rather than ID, we first cleaned the artist table so each artist name appeared only once (keeping the profile with the most followers when two artists shared a name) and renamed artist popularity to `artist_popularity` to avoid confusion with song popularity. We then matched each song's `primary_artist` to the artist table using a left join—meaning every song in our 8 genres was kept, even if its artist wasn't found in the artist file (those unmatched rows simply show blank/`NaN` artist stats, which we examine in Step 3).
8. **Create helpful columns for hit classification, energy groups, and song length.**
   - **`is_popular`:** A simple `1` or `0` flag marking whether a song is a mainstream hit (`popularity` of 70 or higher).
   - **`energy_group`:** Groups songs into `'High Energy (> 0.5)'` or `'Low/Med Energy (<= 0.5)'` so we can easily compare how energy affects popularity within each genre.
   - **`duration_min`:** Converts song length from milliseconds into minutes so it is much easier to read at a glance.

#### Result

After cleaning and combining both files, here are all the columns in our final dataset:

| Column | Data Type | Column | Data Type |
| :--- | :--- | :--- | :--- |
| `'track_id'` | `object` | `'liveness'` | `float64` |
| `'artists'` | `object` | `'valence'` | `float64` |
| `'album_name'` | `object` | `'tempo'` | `float64` |
| `'track_name'` | `object` | `'time_signature'` | `float64` |
| `'popularity'` | `int64` | `'track_genre'` | `object` |
| `'duration_ms'` | `int64` | `'release_date'` | `object` |
| `'explicit'` | `bool` | `'release_year'` | `float64` |
| `'danceability'` | `float64` | `'primary_artist'` | `object` |
| `'energy'` | `float64` | `'followers'` | `float64` |
| `'key'` | `float64` | `'artist_popularity'` | `float64` |
| `'loudness'` | `float64` | `'artist_genres_parsed'` | `object` |
| `'mode'` | `int64` | `'is_popular'` | `int64` |
| `'speechiness'` | `float64` | `'energy_group'` | `object` |
| `'acousticness'` | `float64` | `'duration_min'` | `float64` |
| `'instrumentalness'` | `float64` | | |

Our final cleaned table contains 11,071 rows unique songs and 29 columns. Below are the first 5 songs from our cleaned dataset, showing the key columns most relevant to our analysis (scroll right to view all columns):

| track_name | primary_artist | track_genre | popularity | energy | danceability | acousticness | tempo | followers | is_popular |
|---|---|---|---|---|---|---|---|---|---|
| Unholy (feat. Kim Petras) | Sam Smith | pop | 100 | 0.472 | 0.714 | 0.013 | nan | 16141960.0 | 1 |
| Quevedo: Bzrp Music Sessions, Vol. 52 | Bizarrap | hip-hop | 99 | 0.782 | 0.621 | 0.012 | 128.033 | 2270177.0 | 1 |
| I'm Good (Blue) | David Guetta | pop | 98 | 0.965 | 0.561 | 0.004 | 128.04 | 22429621.0 | 1 |
| Under The Influence | Chris Brown | pop | 96 | 0.69 | 0.733 | 0.064 | 116.992 | 13493933.0 | 1 |
| I Ain't Worried | OneRepublic | pop | 96 | 0.797 | 0.704 | 0.083 | 139.994 | 11636620.0 | 1 |

### Univariate Analysis 
To examine the distribution of our target variable across our 8 chosen genres, we plotted a histogram of `popularity` scores.

<iframe src="assets/univariate_popularity.html" width="100%" height="500" frameborder="0"></iframe>

Track `popularity` shows a pronounced spike at `0` (catalog tracks with minimal recent streams) alongside a roughly bell-shaped distribution centered between `30` and `60`. Only a small fraction of songs reach our hit threshold of `popularity >= 70` (marked by the red dashed line)—even after consolidating all `"pop"` and hybrid pop subgenres—confirming a strong class imbalance that motivates using F1-score rather than raw accuracy when evaluating our predictive models.

### Bivariate Analysis
To investigate how `energy` relates to `popularity` within and across our 8 genres, we compared popularity distributions for high-energy (`> 0.5`) versus low/medium-energy (`<= 0.5`) tracks in each genre.

<iframe src="assets/bivariate_genre_energy.html" width="100%" height="520" frameborder="0"></iframe>

Across genres, higher-energy mainstream genres (`pop`, `hip-hop`, `edm`, `rock`, `alternative`) achieve noticeably higher median popularity than low-energy acoustic genres (`classical`, `jazz`). However, **within** individual genres, the median popularity of high-energy tracks is similar to—or slightly lower than—that of lower-energy tracks, illustrating Simpson's Paradox and showing that `track_genre` confounds the overall link between `energy` and `popularity`.

We also plotted `energy` against `acousticness` across a random sample of 3,000 tracks (colored by genre) to verify that our 8 chosen genres represent genuinely distinct musical styles.

<iframe src="assets/bivariate_energy_acousticness.html" width="100%" height="520" frameborder="0"></iframe>

The scatter plot reveals a clear inverse relationship between `acousticness` and `energy` along with distinct genre clustering: `classical` and `jazz` concentrate in the high-acousticness, low-energy region (bottom right), `edm` and `rock` cluster in the low-acousticness, high-energy region (top left), and `pop`, `hip-hop`, `r-n-b`, and `alternative` bridge the middle—confirming that our genre selection captures meaningful musical differences.

### Interesting Aggregates
Grouping our cleaned dataset by our 8 chosen genres highlights clear differences in sample sizes, audio characteristics, popularity, and artist-join coverage:

| track_genre | Track Count | Mean Energy | Mean Popularity | Hit Rate (>= 70) | Mean Danceability | Mean Acousticness | Unmatched Artist % |
|---|---|---|---|---|---|---|---|
| pop | 7104 | 0.63 | 43.61 | 8.64 | 0.58 | 0.33 | 1.3 |
| hip-hop | 687 | 0.68 | 44.89 | 14.41 | 0.73 | 0.21 | 1.6 |
| r-n-b | 607 | 0.64 | 39.66 | 3.62 | 0.64 | 0.39 | 1.15 |
| edm | 391 | 0.75 | 44.52 | 19.44 | 0.63 | 0.12 | 0.77 |
| rock | 441 | 0.67 | 22.32 | 22.45 | 0.54 | 0.2 | 0.0 |
| alternative | 322 | 0.67 | 34.29 | 22.05 | 0.6 | 0.18 | 18.01 |
| jazz | 788 | 0.34 | 10.64 | 1.52 | 0.51 | 0.73 | 0.38 |
| classical | 731 | 0.19 | 14.31 | 0.27 | 0.39 | 0.92 | 1.09 |

This grouped comparison reveals three key patterns that guide the rest of our analysis:
1. **Consolidated Pop Scale & Genre Confounding:** Combining all `"pop"` and hybrid pop tags creates a comprehensive mainstream `"pop"` benchmark (`Track Count` much larger than single genres), yet high-energy genres like `edm` and `rock` do not automatically outscore moderate-energy genres like `pop` or `r-n-b`, confirming why we must stratify by `track_genre` in Step 4's hypothesis test.
2. **Musical Distinctiveness:** Clear contrasts across `mean_energy`, `mean_danceability`, and `mean_acousticness`—including the separation between `rock` and `alternative`, and between `pop`, `hip-hop`, and `r-n-b`—confirm that our 8 chosen genres represent genuinely distinct musical styles.
3. **Structured Join Missingness:** The `Unmatched Artist %` column varies substantially by genre (with `classical` ensembles failing to match `artists.csv` far more often than mainstream solo artists), directly motivating our permutation tests for **MAR** missingness in Step 3.

While our exploratory analysis here focuses on core audio characteristics (energy, acousticness, and danceability) across our 8 genres, we examine the remaining audio features with artist reach metrics in later modeling sections.

## Assessment of Missingness 

### NMAR Analysis
We believe that **`followers`**, **`artist_popularity`**, and **`artist_genres_parsed`** (all originating from our left join with `artists.csv`) have an underlying **NMAR** (Not Missing at Random) component. Public artist tables are compiled from high-visibility charts and catalog snapshots, so underground or independent artists with very low follower counts—or unstandardized ensemble names—are systematically omitted. Because whether an artist appears in `artists.csv` depends on the artist's own unobserved audience size (`followers` itself), the missingness is partly **NMAR**. Obtaining each track's unique **Spotify Artist ID (`artist_id`)** and **record label / distribution tier** would explain why those profiles failed to match, converting the missingness into **MAR**.

### Missingness Dependency 
To classify the missingness mechanisms using the observed columns in our dataset, we ran **1,000-shuffle permutation tests** at a significance level of $\alpha = 0.05$. We used **Total Variation Distance (TVD)** when testing against categorical columns (`track_genre`) and the **Absolute Difference in Group Means** ($|\bar{x}_{\text{missing}} - \bar{x}_{\text{present}}|$) when testing against quantitative columns (`duration_min`, `valence`, `instrumentalness`):

| Missing Column(s) | Tested Against | Column Type | Test Statistic | Observed Stat | p-value | Conclusion |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`followers`** *(artist join)* | `track_genre` | Categorical | TVD | `0.2944` | `0.0000` | **Dependent (MAR)** |
| **`followers`** *(artist join)* | `duration_min` | Quantitative | $\lvert\Delta \bar{x}\rvert$ | `0.4595` | `0.0020` | **Dependent (MAR)** |
| **`followers`** *(artist join)* | `valence` | Quantitative | $\lvert\Delta \bar{x}\rvert$ | `0.0173` | `0.3230` | **Independent** |
| **`tempo`** *(beat sentinel)* | `track_genre` | Categorical | TVD | `0.0954` | `0.0000` | **Dependent (MAR)** |
| **`tempo`** *(beat sentinel)* | `instrumentalness` | Quantitative | $\lvert\Delta \bar{x}\rvert$ | `0.0316` | `0.0000` | **Dependent (MAR)** |

#### Key Findings and Visual Evidence

1. **Artist-Join Columns (`followers`, `artist_popularity`, `artist_genres_parsed`) — MAR:**
   * **Depends on `track_genre` ($p = 0.0000$) and `duration_min` ($p = 0.0020$):** Because $p < 0.05$ for both variables, we reject the null hypothesis of independence. As shown in the grouped bar chart below, `alternative` tracks account for over **31%** of all missing artist profiles despite making up less than **3%** of matched tracks, whereas `rock` has virtually zero unmatched profiles. Unmatched artist profiles also differ significantly in average song length (`0.46` minutes).
   * **Does not depend on `valence` ($p = 0.3230$):** Because $p > 0.05$, we fail to reject the null hypothesis—musical positivity (`valence`) has nearly the same average whether artist followers are missing or present (`|Diff| = 0.0173`), landing comfortably inside the simulated null distribution below. Because missingness depends on observed features (`track_genre` and `duration_min`), these columns are classified as **MAR** relative to our dataset.

<iframe src="assets/missingness_artist_genre.html" width="100%" height="500" frameborder="0"></iframe>

<iframe src="assets/missingness_perm_valence.html" width="100%" height="500" frameborder="0"></iframe>

2. **Rhythm Sentinel Columns (`tempo`, `time_signature`) — MAR:**
   * **Depends on `track_genre` ($p = 0.0000$) and `instrumentalness` ($p = 0.0000$):** Missing `tempo` values (`20.99%` of tracks) do not occur completely at random (MCAR); instead, they depend significantly on genre and instrumentalness, occurring when Spotify's beat-tracking algorithm encounters ambient or non-percussive recordings lacking a steady pulse. Consequently, `tempo` and `time_signature` are also classified as **MAR**.

Because neither missing artist profiles nor missing tempo values are MCAR, dropping all rows with `NaN` values would discard over 22% of our dataset and disproportionately remove `alternative` and instrumental recordings. Instead, we retain all **11,071 tracks** and impute missing values inside our scikit-learn modeling pipelines.
