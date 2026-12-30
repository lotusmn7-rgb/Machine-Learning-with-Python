import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ratings = pd.DataFrame({
    "Movie A": [5, 4, 0, 0],
    "Movie B": [4, 5, 0, 0],
    "Movie C": [0, 0, 5, 4],
    "Movie D": [0, 0, 4, 5]
}, index=["User 1", "User 2", "User 3", "User 4"])

similarity = cosine_similarity(ratings)

user_index = 0

scores = similarity[user_index].copy()
scores[user_index] = -1

nearest_user = scores.argmax()

unwatched = ratings.iloc[user_index] == 0

recommendations = ratings.iloc[nearest_user][unwatched]

print("Recommended Movies:")
print(recommendations[recommendations > 0])