import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([100, 150, 200, 250, 300])

model = LinearRegression()
model.fit(X, y)

print("Predicted Value:", model.predict([[6]])[0])

plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("House Size")
plt.ylabel("Price")
plt.show()