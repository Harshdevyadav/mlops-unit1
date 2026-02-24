import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

# 1a. Load dataset
print("Loading data...")
data = load_iris(as_frame=True)
X, y = data.data, data.target

# 1b. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1c. Train a Logistic Regression model
print("Training model...")
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 2. Print evaluation metrics
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# 3. Save the trained model
os.makedirs('models', exist_ok=True) # Ensure the directory exists
model_path = 'models/logistic_model.pkl'
joblib.dump(model, model_path)
print(f"Model saved successfully to {model_path}")