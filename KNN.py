from sklearn.neighbors import KNeighborsClassifier

X = [[1, 20], [2, 25], [3, 30],
     [6, 60], [7, 65], [8, 70]]

y = ["Low", "Low", "Low", "High", "High", "High"]

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

print("Prediction:", model.predict([[5, 50]]))