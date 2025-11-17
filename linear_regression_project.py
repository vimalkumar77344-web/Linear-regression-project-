
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Create some sample data
X = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)  # Feature (input)
y = np.array([3, 4, 2, 5, 6, 7])                # Target (output)
print(X)
print(y)

# Step 2: Create and fit the linear regression model
model = LinearRegression()
model.fit(X, y)

# Step 3: Predict values using the fitted model
y_pred = model.predict(X)

# Step 4: Plot the data points and the fitted line
plt.scatter(X, y)
plt.plot(X, y_pred)
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression Fit')
plt.show()
