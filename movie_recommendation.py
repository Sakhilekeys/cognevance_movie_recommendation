import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

print("--- Initializing Movie Recommendation Pipeline ---")

# 1. Standalone dataset representing users, movies, and explicit 1-5 ratings
data = {
    'user_id': ['User_A', 'User_A', 'User_A', 'User_B', 'User_B', 'User_B', 'User_C', 'User_C', 'User_C', 'User_D'],
    'movie_title': ['The Matrix', 'Inception', 'Interstellar', 'The Matrix', 'Inception', 'Toy Story', 'Inception', 'Interstellar', 'Toy Story', 'The Matrix'],
    'rating': [5.0, 4.0, 4.5, 4.0, 5.0, 2.0, 3.0, 4.0, 4.5, 2.0]
}

df = pd.DataFrame(data)
print("\n[Data Sample]:")
print(df.head())

# 2. Pivot data to construct a User-Item Interaction Matrix
user_item_matrix = df.pivot_table(index='user_id', columns='movie_title', values='rating').fillna(0)
print("\n[User-Item Interaction Matrix]:")
print(user_item_matrix)

# 3. Collaborative Filtering: Compute User Similarity using Cosine Distance
user_sim = cosine_similarity(user_item_matrix)
user_sim_df = pd.DataFrame(user_sim, index=user_item_matrix.index, columns=user_item_matrix.index)
print("\n[User Similarity Matrix (Cosine)]:")
print(user_sim_df.round(2))

# 4. Generate Recommendations for a Target User (User_D)
target_user = 'User_D'
print(f"\n--- Generating Movie Recommendations for {target_user} ---")

# Find the most similar user to User_D who isn't User_D themselves
similar_users = user_sim_df[target_user].sort_values(ascending=False)
most_similar_user = similar_users.index[1] 
print(f"Most similar behavioral profile: {most_similar_user} (Similarity: {similar_users[1]:.2f})")

# Suggest highly-rated movies from that similar user that our target user hasn't seen yet
target_user_watched = user_item_matrix.loc[target_user]
similar_user_ratings = user_item_matrix.loc[most_similar_user]

recommendations = []
for movie, rating in similar_user_ratings.items():
    if target_user_watched[movie] == 0 and rating >= 4.0:
        recommendations.append((movie, rating))

print("\n[Recommended Movies]:")
if recommendations:
    for movie, expected_rating in recommendations:
        print(f"⭐ {movie} (Based on shared behavioral interests)")
else:
    print("No immediate unseen matches. Expand dataset constraints.")

# 5. Visualizing Trends: Distribution of Popular Movies
print("\n--- Generating Metric Distribution Chart ---")
plt.figure(figsize=(8, 4))
df.groupby('movie_title')['rating'].mean().sort_values(ascending=False).plot(kind='bar', color='skyblue', edgecolor='black')
plt.title('Highest Rated Movies Across User base')
plt.xlabel('Movie Title')
plt.ylabel('Average Rating Metric')
plt.tight_layout()
print("Close the chart window manually to finish execution.")
plt.show()