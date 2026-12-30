import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

X = [[20, 20000], [22, 22000], [25, 25000],
     [35, 50000], [38, 55000], [40, 60000]]

model = KMeans(n_clusters=2, random_state=42, n_init=10)
model.fit(X)

print("Cluster Labels:", model.labels_)

plt.scatter([x[0] for x in X],
            [x[1] for x in X],
            c=model.labels_)

plt.xlabel("Age")
plt.ylabel("Income")
plt.show()