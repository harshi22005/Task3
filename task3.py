import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load your dataset
df = pd.read_csv("C:\\Users\\G HARSHITHA\\Downloads\\archive (4).zip")     # put your correct CSV name here
print(df.head())

# Simple Linear Regression — using "area" to predict "price"
X = df[["area"]]        # corrected column name
y = df["price"]         # corrected column name

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit Model
model = LinearRegression()
model.fit(X_train, y_train)

# Outputs
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Plot
plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color='red', label="Predicted")
plt.xlabel("Area")
plt.ylabel("Price")
plt.legend()
plt.show()

 

