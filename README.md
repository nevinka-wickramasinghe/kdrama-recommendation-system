# K-Drama Hybrid Recommendation System

![kdrama recommendation system Overview](https://github.com/nevinka-wickramasinghe/kdrama-recommendation-system/blob/main/overview.jpg)

## Overview
This project outlines the development of a **K-Drama Recommendation System** utilizing a hybrid approach combining **user-based collaborative filtering (CF)** and **content-based similarity (CB)**. The system predicts personalized K-Drama recommendations based on user input, leveraging two datasets: K-Drama metadata and user interaction/ratings data.

## Objectives
- Build a recommendation system that can suggest personalized K-Dramas.  
- Combine collaborative filtering (user patterns) and content-based similarity (metadata features) for more accurate recommendations.  
- Provide an interactive dashboard to allow users to select a K-Drama, choose the number of recommendations, and adjust hybrid weights.  
- Enable explainability by showing why certain dramas were recommended (shared genres, actors, etc.).

## Data Collection
The project utilizes **two primary datasets**:

1. **K-Drama Metadata Dataset (`kdrama_list.csv`)**: Contains information for each K-Drama, including title, year, genres, tags, synopsis, and actors.  
2. **K-Drama Interactions Dataset (`kdrama_interactions.csv`)**: Contains user ratings for dramas, including user IDs, drama IDs, and rating values.

**Sources**:  
- Kaggle: https://www.kaggle.com/datasets/saikalbatyrbekova/korean-dramas-dataset-eda
- Synthetic interaction data created for testing purposes

## Data Cleaning and Transformation
- Added a `Drama ID` column to metadata to match the interactions dataset.  
- Checked for missing or null values in critical columns (`title`, `genre`, `description`, `actors`).  
- Created a **profile column** by combining `genre + tags + description + actors` for content-based similarity calculations.  
- Ensured all text data is clean (removed extra spaces, handled missing values) to avoid TF-IDF errors.

## Methods
1. Calculate Item-Based Similarity Using Pearson Correlation (Collaborative Filtering)
- Converted interactions data into a **user×drama rating matrix**.  
- Computed **Pearson correlation** between dramas to measure similarity based on user ratings.  
- Normalized similarity scores to a 0–1 scale for combination with content-based scores.

2. Content-Based Similarity
- Created a **text profile** for each drama using genres, tags, synopsis, and actors.  
- Applied **TF-IDF vectorization** to convert text into numeric features.  
- Calculated **cosine similarity** between dramas based on these vectors.  
- Handled empty profiles or missing metadata by falling back to title and genre to avoid empty vocabulary errors.

## Recommendation Engine
**Hybrid Score:**

\[
\text{Hybrid Score} = \alpha \times \text{CF Score} + (1 - \alpha) \times \text{CB Score}
\]

Where **α** is the collaborative weight set by the user.  

- Sorted dramas by hybrid score to recommend the top N dramas.  
- Provided reasons for recommendations based on shared genres or actors.

## User Interaction
**Dashboard (Streamlit):**  
- Select a K-Drama from a dropdown.  
- Set the number of recommendations.  
- Adjust collaborative weight (α) slider.  
- View recommended dramas, hybrid/CF/CB scores, and short explainable reasons.

**Visualization:**  
- Bar chart showing hybrid scores and contribution of CF/CB scores.

## Conclusion
- Developed a hybrid K-Drama recommendation system combining CF and CB to provide personalized and explainable recommendations.  
- Implemented robust text preprocessing to avoid errors in TF-IDF vectorization.  
- The system is interactive, allowing users to adjust parameters and understand why recommendations are made.
