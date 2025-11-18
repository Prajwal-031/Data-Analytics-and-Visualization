import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
# -----------------------------------------------------
# 1. Load a sample dataset
# -----------------------------------------------------
# We'll use the built-in 'Iris' dataset for demonstration
from sklearn.datasets import load_iris
iris = load_iris()

# Create a DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)   
df['species'] = iris.target

print("=== Step 1: Loaded Dataset ===")
print(df.head(), "\n")

# -----------------------------------------------------
# 2. Identify and count missing values
# -----------------------------------------------------
print("=== Step 2: Missing Values in Each Column ===")
print(df.isnull().sum(), "\n")

# -----------------------------------------------------
# 3. Drop duplicate rows
# -----------------------------------------------------
# Intentionally add a duplicate row to show how it works
df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
print(f"Shape before removing duplicates: {df.shape}")

# Remove duplicates
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}\n")

# -----------------------------------------------------
# 4. Detect and remove outliers using IQR method
# -----------------------------------------------------
# We'll use the Interquartile Range (IQR) method for numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns

Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1

# Condition for filtering rows without outliers
condition = ~((df[numeric_cols] < (Q1 - 1.5 * IQR)) | (df[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
df_no_outliers = df[condition]

print("=== Step 3: Data shape after removing outliers ===")
print(df_no_outliers.shape, "\n")

# -----------------------------------------------------
# 5. Identify most positively and negatively correlated attributes
# -----------------------------------------------------
correlation_matrix = df_no_outliers.corr()

# Find the most positively and negatively correlated attribute pairs
corr_unstacked = correlation_matrix.unstack().sort_values(ascending=False)

# Remove self-correlations (value = 1)
corr_unstacked = corr_unstacked[corr_unstacked != 1]

most_positive = corr_unstacked.head(1)
most_negative = corr_unstacked.tail(1)

print("=== Step 4: Correlation Analysis ===")
print("Most positively correlated attributes:\n", most_positive, "\n")
print("Most negatively correlated attributes:\n", most_negative, "\n")

# -----------------------------------------------------
# 6. Optional: Visualize correlations
# -----------------------------------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap (Cleaned Data)")
plt.show()
