import numpy as np
from sklearn.linear_model import LinearRegression
from scipy import stats

X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([40, 50, 60, 70, 80])

# Statistical modelling
result = stats.linregress(X.flatten(), y)
print("Correlation:", result.rvalue)
print("P-value:", result.pvalue)

# Machine learning
model = LinearRegression()
model.fit(X, y)

print("Predicted Marks:", model.predict([[6]])[0])