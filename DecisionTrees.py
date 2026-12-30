from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

X = [[1], [2], [3], [4], [5], [6]]
y = ["Fail", "Fail", "Fail", "Pass", "Pass", "Pass"]

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X, y)

print("Prediction:", model.predict([[5]]))

plot_tree(model, feature_names=["Hours"],
          class_names=model.classes_, filled=True)
plt.show()