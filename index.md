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
