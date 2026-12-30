import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = load_iris()

X = StandardScaler().fit_transform(data.data)

pca = PCA(n_components=2)
reduced = pca.fit_transform(X)

print("Original Shape:", data.data.shape)
print("Reduced Shape:", reduced.shape)
print("Explained Variance:", pca.explained_variance_ratio_)

plt.scatter(reduced[:, 0], reduced[:, 1], c=data.target)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA")
plt.show()