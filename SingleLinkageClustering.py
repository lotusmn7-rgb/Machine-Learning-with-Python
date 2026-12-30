import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

X = [[1, 2], [2, 3], [3, 4], [8, 8], [9, 9]]

linked = linkage(X, method="single")

dendrogram(linked)
plt.title("Single Linkage Clustering")
plt.show()