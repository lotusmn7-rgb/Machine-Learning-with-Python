import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

X = [[20, 20000], [22, 22000], [25, 25000],
     [35, 50000], [38, 55000], [40, 60000]]

linked = linkage(X, method="ward")

dendrogram(linked)
plt.title("Hierarchical Clustering")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()