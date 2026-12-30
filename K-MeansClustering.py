import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

X = [[20, 20000], [22, 22000], [25, 25000],
     [35, 50000], [38, 55000], [40, 60000]]

model = KMeans(n_clusters=2, random_state=42, n_init=10)
model.fit(X)

print("Labels:", model.labels_)
print("Centers:", model.cluster_centers_)

plt.scatter([i[0] for i in X], [i[1] for i in X],
            c=model.labels_)
plt.show()