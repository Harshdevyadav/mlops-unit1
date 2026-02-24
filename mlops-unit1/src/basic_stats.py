import pandas as pd
from sklearn.datasets import load_iris

# Load dataset
data = load_iris(as_frame=True)
df = data.frame

print("Dataset Shape:", df.shape)
print("\nBasic Statistics:")
print(df.describe())