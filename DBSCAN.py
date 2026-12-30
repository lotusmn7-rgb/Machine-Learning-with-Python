import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

X = [[1, 2], [2, 2], [2, 3],
     [8, 8], [8, 9], [9, 8], [20, 20]]

X_scaled = StandardScaler().fit_transform(X)

model = DBSCAN(eps=0.5, min_samples=2)
labels = model.fit_predict(X_scaled)

print("Cluster Labels:", labels)

plt.scatter([i[0] for i in X],
            [i[1] for i in X], c=labels)
plt.title("DBSCAN Clustering")
plt.show()