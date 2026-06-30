# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("Advertising.csv")

# Display first 5 rows
print(df.head())

# Select features
X = df[['TV', 'Radio', 'Newspaper']]

# Select target
y = df['Sales']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict sales
predictions = model.predict(X_test)

# Print accuracy
print("R2 Score:", r2_score(y_test, predictions))