# Does energy drive song popularity, regardless of genre?

**Author:** Kelis Zhao

## Introduction

### General Introduction
Spotify is one of the world’s largest digital music streaming platforms, hosting tens of millions of tracks across hundreds of genres and shaping how listeners discover new music globally.

This dataset captures key musical attributes and commercial performance metrics across a wide cross-section of streaming music, offering information for understanding listener preferences, genre dynamics, and hit-making patterns. It includes a variety of features ranging from low-level acoustic measurements and rhythmic structure to explicit content flags and overall track popularity scores.

In the music industry, the concept of track **energy**, a measure of intensity, speed, and loudness, is often assumed to play a major role in capturing listener attention and driving streaming success. Beyond its immediate impact on the mood of a song, high energy is frequently associated with upbeat playlists, radio airplay, and mainstream appeal. However, different music genres naturally operate at vastly different baseline energy levels and audience sizes.

The central question we are interested in investigating is: **Do tracks with higher `energy` achieve greater listener `popularity` on Spotify, and does this relationship hold within individual music genres, or does `genre` confound it?** We use exploratory data analysis and stratified permutation testing to test the impact of `energy` on `popularity` both overall and within genres, and we subsequently build binary classification models using pre-release audio features to predict whether a song will become a mainstream hit (`popularity >= 70`). Understanding whether audio intensity truly drives popularity, or whether genre is the real underlying factor, helps artists, producers, and playlist curators make more informed creative and strategic decisions.

### Dataset Overview
The first dataset, `tracks` contains **114,000 rows** across **114 genres**. 

| Column | Description |
| :--- | :--- |
| **`track_id`** | Spotify's unique identifier for the track |
| **`artists`** | Name(s) of the artist(s); multiple artists are separated by semicolons |
| **`album_name`** | Name of the album |
| **`track_name`** | Name of the track |
| **`popularity`** | Spotify popularity score from `0–100`, based on total plays and recency (`Higher = more popular`) |
| **`duration_ms`** | Duration of the track in milliseconds |
| **`release_date`** | Release date of the track (format varies: `YYYY-MM-DD`, `YYYY-MM`, or `YYYY`) |
| **`explicit`** | Whether the track contains explicit content |
| **`danceability`** | How suitable the track is for dancing, based on tempo, rhythm stability, and beat strength (`0–1`) |
| **`energy`** | Perceptual intensity and activity: fast, loud, noisy tracks score high; classical scores low (`0–1`) |
| **`key`** | The musical key of the track (`0 = C`, `1 = C♯`, ..., `11 = B`; `-1` if no key was detected) |
| **`loudness`** | Overall loudness of the track in decibels (`dB`), typically ranging from `-60` to `0 dB` |
| **`mode`** | Whether the track is in a major (`1`) or minor (`0`) key |
| **`speechiness`** | Presence of spoken words: values above `0.66` are likely spoken word content; below `0.33` is music (`0–1`) |
| **`acousticness`** | Confidence that the track is acoustic rather than electronically produced (`0–1`) |
| **`instrumentalness`** | Probability that the track contains no vocals: values above `0.5` suggest instrumental content (`0–1`) |
| **`liveness`** | Probability that the track was recorded with a live audience (`0–1`) |
| **`valence`** | Musical positiveness: high values sound happy and cheerful; low values sound sad or angry (`0–1`) |
| **`tempo`** | Estimated beats per minute (`BPM`) |
| **`time_signature`** | Estimated number of beats per measure (typically `3` or `4`) |
| **`track_genre`** | Genre of the track, as labeled by Spotify |

The second dataset, `artists`, contains 1,162,095 rows and each row contains the following details of an artist:
| Column | Description |
| :--- | :--- |
| **`id`** | Spotify's unique identifier for the artist |
| **`name`** | Name of the artist |
| **`followers`** | Total number of followers on Spotify |
| **`popularity`** | Artist-level popularity score from `0–100` (distinct from track popularity) |
| **`genres`** | List of genre tags associated with the artist, stored as a string (e.g., `"['indie rock', 'alternative']"`) |

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning
To get our datasets ready for analysis, we cleaned and combined Spotify's track and artist tables through the following steps:

1. **Drop columns irrelevant to our analysis.**
   - `Unnamed: 0`, `duration_ms`, `key`, `mode`, `time_signature`, and the duplicate `name` column from the artist join to keep the dataset focused on musical qualities that can help answer our central question.
   - `Unnamed: 0` & `name`: Raw CSV row indices and redundant join keys that carry no analytical value.
   - `key`, `mode`, & `time_signature`: Music theory descriptors that capture technical notation and frequently contain noisy audio-analyzer estimates on non-standard or ambient tracks.
   - `duration_ms`: Raw millisecond track length, excluded so our models focus on the musical style and audio profile of a song rather than runtime.
2. **Standardize genre labels and group all "Pop" styles together.**
   - In the raw data, pop music is split into many regional and hybrid tags (`pop`, `k-pop`, `j-pop`, `mandopop`, `indie-pop`, and `pop-film`) with inconsistent capitalization and spacing. We cleaned the text formatting and grouped every tag containing the word `"pop"` into a single `"pop"` category so all pop songs could be evaluated together rather than scattered across dozens of small sub-labels.
3. **Remove duplicate songs and focus on 8 distinct music genres.**
   - Because Spotify often features the same song across multiple genres, identical tracks appear multiple times in the dataset. We kept only one entry per song (retaining its highest popularity score) so popular tracks wouldn't be counted twice and skew our results. We then narrowed the dataset down to 8 contrasting genres—`pop`, `hip-hop`, `r-n-b`, `edm`, `rock`, `alternative`, `jazz`, and `classical`—to compare very different styles of music while keeping in mind mainstream popularity.
4. **Inspect the starting columns and data types.**
   - Before making changes, we checked how each column was stored across both raw files to see which columns needed reformatting before we could analyze or combine them.

   **`music_tracks.csv` Starting Columns:**

   | Column | Data Type | 
   | :--- | :--- | 
   | `'track_id'` | Text (`object`) | 
   | `'artists'` | Text (`object`) | 
   | `'album_name'` | Text (`object`) | 
   | `'track_name'` | Text (`object`) | 
   | `'popularity'` | Whole Number (`int64`) | 
   | `'explicit'` | True/False (`bool`) | 
   | `'danceability'` | Decimal (`float64`) |
   | `'energy'` | Decimal (`float64`) | 
   | `'loudness'` | Decimal (`float64`) | 
   | `'speechiness'` | Decimal (`float64`) | 
   | `'acousticness'` | Decimal (`float64`) | 
   | `'instrumentalness'` | Decimal (`float64`) | 
   | `'liveness'` | Decimal (`float64`) | 
   | `'valence'` | Decimal (`float64`) |
   | `'tempo'` | Decimal (`float64`) | 
   | `'track_genre'` | Text (`object`) | 
   | `'release_date'` | Text (`object`) | 

   **`artists.csv` Starting Columns:**

   | Column | Data Type | 
   | :--- | :--- |
   | `'id'` | Text (`object`) | 
   | `'name'` | Text (`object`) | 
   | `'followers'` | Decimal (`float64`) | 
   | `'genres'` | Text (`object`) |
   | `'popularity'` | Whole Number (`int64`) | 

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

| Column | Data Type |
| :--- | :--- |
| `'track_id'` | `object` |
| `'artists'` | `object` |
| `'album_name'` | `object` |
| `'track_name'` | `object` |
| `'popularity'` | `int64` |
| `'explicit'` | `bool` |
| `'danceability'` | `float64` |
| `'energy'` | `float64` |
| `'loudness'` | `float64` |
| `'speechiness'` | `float64` |
| `'acousticness'` | `float64` |
| `'instrumentalness'` | `float64` |
| `'liveness'` | `float64` |
| `'valence'` | `float64` |
| `'tempo'` | `float64` |
| `'track_genre'` | `object` |
| `'release_year'` | `float64` |
| `'primary_artist'` | `object` |
| `'followers'` | `float64` |
| `'artist_genres_parsed'` | `object` |
| `'energy_group'` | `object` |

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
We examined the missingness of **`followers`** in our merged DataFrame by running **1,000-shuffle permutation tests** against **`track_genre`** (categorical) and **`valence`** (quantitative) to determine whether its missingness depends on other observed columns.

#### 1. Artist Followers (`followers`) and Music Genre (`track_genre`)
* **Null Hypothesis:** The missingness of `followers` does not depend on `track_genre` (the genre distribution of tracks with missing `followers` is the same as the genre distribution of tracks with present `followers`).
* **Alternative Hypothesis:** The missingness of `followers` does depend on `track_genre`.
* **Test Statistic:** The Total Variation Distance (TVD) between the `track_genre` distribution of the group with missing `followers` and the group with present `followers`.
* **Significance Level:** `0.05`
* **Result:** Observed $\text{TVD} = 0.2944$, **$p = 0.0000$**. Because $p < 0.05$, we reject the null hypothesis and conclude that the missingness of `followers` **does depend** on `track_genre`—for example, `alternative` tracks account for over 31% of unmatched artist profiles compared to under 3% of matched tracks—demonstrating **MAR** behavior with respect to genre.

<iframe src="assets/missingness_artist_genre.html" width="100%" height="500" frameborder="0"></iframe>


#### 2. Artist Followers (`followers`) and Musical Positivity (`valence`)
* **Null Hypothesis:** The missingness of `followers` does not depend on `valence` (the mean `valence` of tracks with missing `followers` is the same as that of tracks with present `followers`).
* **Alternative Hypothesis:** The missingness of `followers` does depend on `valence`.
* **Test Statistic:** The absolute difference in mean `valence` between the group with missing `followers` and the group with present `followers`.
* **Significance Level:** `0.05`
* **Result:** Observed $|\Delta \bar{x}| = 0.0173$, **$p = 0.3230$**. Because $p > 0.05$, we fail to reject the null hypothesis and conclude that the missingness of `followers` **does not depend** on `valence`.

<iframe src="assets/missingness_perm_valence.html" width="100%" height="500" frameborder="0"></iframe>

Because `followers` missingness depends on `track_genre` rather than occurring completely at random (MCAR), dropping rows with `NaN` would disproportionately remove `alternative` tracks. Instead, we retain all **11,071 tracks** and impute missing values inside our modeling pipelines.

## Hypothesis Testing
As mentioned previously, we are curious about whether high-energy songs and lower-energy songs achieve the same popularity on Spotify. By high-energy songs, we are talking about tracks with an `'energy'` score greater than `0.5` (`High Energy (> 0.5)`), and the rest of the tracks are in the `Low/Med Energy (<= 0.5)` group.

However, we also noticed that different music genres have very different energy levels and baseline popularity—for example, `pop` and `edm` tracks tend to be much higher energy and more popular than `jazz` and `classical` tracks. Because of this, we ran two **1,000-shuffle permutation tests**:
1. **Shuffling across the whole dataset:** Shuffling the energy labels across all 11,071 songs at once (ignoring genre).
2. **Shuffling within each genre:** Shuffling the energy labels strictly within each `'track_genre'` so we compare high-energy and low/medium-energy songs against other songs in the **same genre**.

To investigate this question, we set up our permutation tests with the following hypotheses, test statistic, and significance level:

* **Null Hypothesis:** Within the same music genre, High Energy (`energy > 0.5`) and Low/Med Energy (`energy <= 0.5`) tracks have the same average popularity (any observed difference in mean popularity is just due to random chance).
* **Alternative Hypothesis:** High Energy (`energy > 0.5`) tracks have a **higher** average popularity than Low/Med Energy (`energy <= 0.5`) tracks.
* **Test Statistic:** The difference in mean `'popularity'` between High Energy tracks and Low/Med Energy tracks (`Mean(High Energy) - Mean(Low/Med Energy)`).
* **Significance Level:** `0.05`

We chose to run a permutation test because we do not know the underlying population distribution of Spotify popularity scores—`'popularity'` is bounded between `0` and `100` and is heavily skewed with many `0`s in genres like `jazz` and `classical`—and we want to check whether the two energy groups look like they come from the same distribution. We chose the difference in mean popularity between the two groups instead of the absolute difference because we have a **directional hypothesis**—specifically, that high-energy songs have *higher* popularity than low/medium-energy songs. Using the signed difference lets us see which group actually has the higher average popularity, directly answering our question. By shuffling within each `'track_genre'`, this ensures that the popularity gap isn't just caused by `pop` and `edm` having higher baseline popularity than `jazz` and `classical`.

### Results and Conclusion

To run the tests, we split the dataset into `High Energy (> 0.5)` (7,243 tracks) and `Low/Med Energy (<= 0.5)` (3,828 tracks). The **observed test statistic is `+10.3060`**, meaning high-energy tracks have an average popularity score **10.3060 points higher** than low/medium-energy tracks.

| Shuffle Method | Observed Mean Difference | p-value | Decision (`alpha = 0.05`) |
| :--- | :---: | :---: | :--- |
| **Shuffled Across the Whole Dataset** | `+10.3060` | `0.0000` | Reject Null Hypothesis |
| **Shuffled Within Each Genre** | `+10.3060` | `0.0000` | Reject Null Hypothesis |

<iframe src="assets/hypothesis_test_energy.html" width="100%" height="500" frameborder="0"></iframe>

Then we shuffled the energy labels **1,000 times**—first across the whole dataset, and second strictly within each genre—to collect 1,000 simulated mean differences for each approach. In both cases, none of the 1,000 simulated shuffles came close to `+10.3060`, giving us a **p-value of `0.0000`** (`p < 0.05`).

**Conclusion:** Because our p-value of `0.0000` is below our `0.05` significance level, we **reject the null hypothesis**. This provides strong statistical evidence that high-energy songs tend to have higher average popularity than low/medium-energy songs, and that this pattern holds **even when comparing songs within the same genre** (though because this is observational data rather than a controlled experiment, we cannot conclude that energy directly causes higher popularity).

## Framing a Prediction Problem

Building on our previous findings where we saw that musical energy, audio characteristics, and genre are strongly tied to a song's success on Spotify, we frame our prediction task as a **binary classification** problem: predicting whether a track will become a mainstream hit (**`'is_popular'`**) at the time of its release.

* **Response Variable:** `'is_popular'`, a binary column equal to `1` if the track's `'popularity'` score is `>= 70` (mainstream hit) and `0` otherwise (`< 70`). We chose `'is_popular'` as our response variable because a popularity score of `70` or higher separates mainstream hits from regular catalog tracks, allowing us to test whether a song's audio profile and genre can predict mainstream success before the track accumulates streaming momentum.
* **Evaluation Metric:** To evaluate our model, we will use **F1-score** instead of accuracy. In our dataset, the classes are heavily imbalanced—most tracks fall below a popularity score of `70` (`'is_popular' == 0`), while mainstream hits (`'is_popular' == 1`) make up a much smaller portion of the data. If we used accuracy, a model's performance could be misleading because simply predicting `0` ("not popular") for every track would still yield high accuracy without identifying any actual hits. F1-score gives us a much more reliable measure of how well the model catches true hits without making excessive false-positive predictions.
* **Features Known at the Time of Prediction:** The information we have prior to making a prediction consists only of features available when a track is first released: its audio features (`'danceability'`, `'energy'`, `'loudness'`, `'speechiness'`, `'acousticness'`, `'instrumentalness'`, `'liveness'`, `'valence'`, `'tempo'`), release metadata (`'track_genre'`, `'explicit'`, `'release_year'`), and pre-release artist reach (`'followers'`). We exclude `'popularity'` (since it directly defines `'is_popular'`) and `'artist_popularity'` (since it updates after release alongside current streaming performance, which would cause data leakage), as well as raw IDs and text names.

To make sure our model reflects a realistic prediction scenario—evaluating a newly uploaded track **right at the moment of release**—we only train on features known at release time and exclude all post-release or target-derived columns:

| Feature Group | Columns Used | Why Known at Time of Release |
| :--- | :--- | :--- |
| **Audio Features** | `'danceability'`, `'energy'`, `'loudness'`, `'speechiness'`, `'acousticness'`, `'instrumentalness'`, `'liveness'`, `'valence'`, `'tempo'` | Extracted directly from the song's audio file by Spotify's audio analyzer upon upload, before any listeners stream it. |
| **Release Metadata** | `'track_genre'`, `'explicit'`, `'release_year'` | Provided by the artist or label when submitting the track for release. |
| **Pre-Release Artist Reach** | `'followers'` | Represents the primary artist's existing audience size going into the release *(with missing values imputed inside our pipeline)*. |

#### Columns Excluded to Prevent Leakage and Overfitting
* **`'popularity'`:** Excluded because `'is_popular'` is computed directly from `'popularity' >= 70`.
* **`'artist_popularity'`:** Excluded because Spotify updates an artist's overall popularity score dynamically based on how well their current tracks are streaming (reflects post-release performance and would leak target information into our features).
* **Identifiers and Redundant Columns (`'track_id'`, `'track_name'`, `'album_name'`, `'artists'`, `'primary_artist'`, `'artist_genres_parsed'`, `'energy_group'`):** Raw IDs and song/artist names do not generalize to new releases, `'track_genre'` already captures the standardized genre, and `'energy_group'` is just a simplified binary version of continuous `'energy'`.

## Baseline Model

For our baseline model, we built a **Decision Tree Classifier** (`DecisionTreeClassifier`) wrapped inside a single `sklearn` `Pipeline` to predict whether a track will become a mainstream hit (`'is_popular'`). Before training, we split our 11,071 tracks into an **80% training set** (8,856 tracks) and a **20% test set** (2,215 tracks) using a stratified split so both sets preserve the exact same proportion of hits (`8.98%`) and non-hits (`91.02%`), allowing us to evaluate how well the model generalizes to unseen data.


We trained our baseline model using **13 features** available at the time of release:

* **11 Quantitative Features:** `'danceability'`, `'energy'`, `'loudness'`, `'speechiness'`, `'acousticness'`, `'instrumentalness'`, `'liveness'`, `'valence'`, `'tempo'`, `'release_year'`, and `'followers'`. We kept these numerical values as-is without scaling, and used median imputation (`SimpleImputer(strategy="median")`) inside our pipeline to fill in the missing `'followers'` and `'tempo'` values using only the training data.
* **2 Nominal Features:** `'track_genre'` (8 genres) and `'explicit'` (`True` or `False`). Since these categories have no natural ranking, we converted them into separate binary (`0`/`1`) indicator columns using `OneHotEncoder(handle_unknown="ignore")`.


### Baseline Model Performance and Evaluation

| Metric | Training Set | Unseen Test Set |
| :--- | :---: | :---: |
| **F1-Score** | `0.9886` | `0.2217` |
| **Accuracy** | — | `0.8605` |


Our baseline model is **not good enough for practical hit prediction**, for two main reasons:
1. **Severe Overfitting:** Because we used an unpruned `DecisionTreeClassifier` with no depth or leaf-size restrictions, the tree essentially memorized the training set—achieving a near-perfect training F1-score of **`0.9886`**—while generalizing poorly to unseen songs, where its test F1-score dropped sharply to **`0.2217`**.
2. **Class Imbalance and Unengineered Features:** Although the baseline model achieved **`0.8605` (86.05%) test accuracy**, that number is misleading because 91.02% of test tracks are non-hits (`0`). On the minority class (`'is_popular' == 1`), both precision (`0.22`) and recall (`0.22`) are low, meaning the model misses 78% of real hits and generates many false alarms. Skewed features like `'followers'` and unpruned single-tree splits limit its ability to separate mainstream hits from regular releases.

In the next section, we will improve generalization and test F1-score by adding domain-driven engineered features, applying appropriate transformations, and tuning model hyperparameters using cross-validation.

## Final Model

To improve upon our baseline model's poor generalization (`0.2217` test F1-score), we built a **Random Forest Classifier** (`RandomForestClassifier`) inside a single end-to-end `sklearn` `Pipeline`, trained and evaluated on the exact same 80/20 stratified train-test split used in Step 6.


We engineered **three new domain-driven features** inside our pipeline:

1. **`'log_followers'` (`log(1 + followers)`):** Artist follower counts span several orders of magnitude—from small independent artists with a few hundred followers to global superstars with tens of millions—creating extreme right-skew. From the perspective of music distribution, gaining your first `100,000` followers represents a massive leap in algorithmic playlist visibility compared to going from `10,000,000` to `10,100,000`. A log transformation captures this diminishing marginal return of audience reach.
2. **`'song_age'` (`2023 - release_year`):** Spotify's `'popularity'` score heavily reflects recent streaming momentum and current editorial playlist rotation, whereas older catalog releases accumulate streams at a very different pace than new releases. Explicitly encoding track age helps the model separate modern viral/playlist releases from legacy catalog songs.
3. **`'party_intensity'` (`danceability * energy`):** Our hypothesis test in Step 4 showed that high `'energy'` is strongly tied to track popularity even within the same genre, while `'danceability'` captures rhythmic suitability for mainstream listening. Multiplying them creates an interaction feature that isolates upbeat, high-tempo playlist tracks—the sonic profile most common among mainstream Top-40 and workout/party hits.


Our final model uses a **Random Forest Classifier** because averaging predictions across hundreds of decorrelated decision trees directly addresses the severe overfitting of our single baseline tree while capturing non-linear interactions between audio features, genre, and artist reach.

Using **5-fold cross-validation (`GridSearchCV` scoring on F1-score)** across 36 candidate combinations (180 total fits) on the training set, we searched across four key hyperparameters:
* **`max_depth`** (`[12, 18, None]`) and **`min_samples_leaf`** (`[2, 5, 10]`) to prevent trees from memorizing noisy individual songs;
* **`class_weight`** (`["balanced", "balanced_subsample"]`) to counter the `91% / 9%` class imbalance so the model actively identifies minority-class hits;
* **`n_estimators`** (`[200, 300]`) to stabilize variance across the ensemble.

The best cross-validated configuration achieved a **5-fold CV F1-score of `0.4104`** with the following optimal hyperparameters:
* **`class_weight`:** `'balanced'`
* **`max_depth`:** `12`
* **`min_samples_leaf`:** `5`
* **`n_estimators`:** `200`


### Final Model vs. Baseline Model Performance

| Model | Features Used | Training F1-Score | Unseen Test F1-Score | Unseen Test Accuracy |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline (`DecisionTreeClassifier`)** | 13 raw features (`OHE` + median imputation) | `0.9886` | `0.2217` | `0.8605` |
| **Final (`RandomForestClassifier`)** | 13 features + 3 engineered features + `StandardScaler` | `0.7059` | `0.3326` | `0.8713` |

<iframe src="assets/final_confusion_matrix.html" width="100%" height="480" frameborder="0"></iframe>

**How Our Final Model Improves Over the Baseline:**
* **Substantial Jump in Test F1-Score (`+50.0%` Relative Gain):** On the exact same unseen test set of 2,215 tracks, our Final Model improved test F1-score from **`0.2217`** to **`0.3326`** (and raised test accuracy from **`0.8605`** to **`0.8713`**). Both hit precision (`0.22` $\rightarrow$ `0.31`) and hit recall (`0.22` $\rightarrow$ `0.36`, catching **71 out of 199** unseen hits vs. only 44 in the baseline) improved substantially.
* **Dramatically Reduced Overfitting:** While the unpruned baseline tree memorized the training set (`0.9886` train F1 vs. `0.2217` test F1, a `0.7669` gap), capping tree depth at `12`, requiring at least `5` samples per leaf, and ensembling `200` trees lowered training F1 to **`0.7059`** while boosting unseen test performance—confirming that the model learned generalizable musical and artist-reach patterns rather than noise.

## Fairness Analysis

To evaluate whether our Final Model performs equitably across different types of releases on the unseen test set (2,215 tracks), we conducted a **fairness analysis** comparing model performance across content rating groups:

* **Group X (`Non-Explicit Tracks`):** Songs where `'explicit' == False` (**2,082** test tracks).
* **Group Y (`Explicit Tracks`):** Songs where `'explicit' == True` (**133** test tracks).
* **Evaluation Metric:** **F1-score**, matching our primary classification metric from Steps 5–7. We want to test whether our hit-prediction model performs worse at identifying mainstream hits among non-explicit releases than among explicit releases.

### Hypotheses, Test Statistic, and Significance Level

* **Null Hypothesis:** Our Final Model is fair. Its F1-score for non-explicit tracks (Group X) and explicit tracks (Group Y) are roughly the same, and any observed difference is due to random chance.
* **Alternative Hypothesis:** Our Final Model is unfair. Its F1-score for non-explicit tracks (Group X) is **lower** than its F1-score for explicit tracks (Group Y).
* **Test Statistic:** The signed difference in F1-score between Group X and Group Y: `F1(Non-Explicit) - F1(Explicit)`.
* **Significance Level:** `0.05`

---

### Permutation Test Results and Conclusion

Evaluating our unmodified Final Model from Step 7 on the unseen test set produced the following F1-scores:

| Group | Test Tracks | Actual Hits | Predicted Hits | Observed F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Group X: Non-Explicit (`explicit == False`)** | `2,082` | `167` | `189` | `0.2921` |
| **Group Y: Explicit (`explicit == True`)** | `133` | `32` | `39` | `0.5352` |
| **Difference (`F1_X - F1_Y`)** | — | — | — | **`-0.2431`** |

<iframe src="assets/fairness_permutation_test.html" width="100%" height="480" frameborder="0"></iframe>

We then randomly shuffled the `'explicit'` group labels across the 2,215 test predictions **1,000 times** (keeping our Final Model's predictions fixed) to simulate the null distribution of `F1(Non-Explicit) - F1(Explicit)` under fairness, resulting in a **p-value of `0.0140`**.

**Conclusion:** Because our p-value of **`0.0140`** is below our `0.05` significance level, we **reject the null hypothesis**. There is statistically significant evidence that our Final Model performs worse on non-explicit tracks (`F1 = 0.2921`) than on explicit tracks (`F1 = 0.5352`). In our dataset, explicit tracks have a much higher base rate of mainstream hits (`32 / 133 = 24.1%` vs. `167 / 2,082 = 8.0%` for non-explicit tracks) and cluster heavily in high-momentum pop and hip-hop releases, making hit patterns easier for the model to separate among explicit songs than across the broader, more heterogeneous pool of non-explicit releases.
