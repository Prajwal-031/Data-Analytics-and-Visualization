"""
Script Name: descriptive_statistics.py
Description: 
    This script performs detailed statistical analysis on the Iris dataset.
    It computes:
    1. Central Tendency (Mean, Median, Mode)
    2. Dispersion (Std Dev, Standard Error)
    3. 95% Confidence Intervals using Scipy
    4. Correlation Matrix visualization
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
# Step 1: Load Iris data as a DataFrame


iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['class'] = iris.target  # 0=setosa, 1=versicolor, 2=virginica
# Step 2: Compute mean, mode, median, std, confidence interval, standard error for each feature
print("Statistical measures for each feature:")
for feature in iris.feature_names:
    vals = df[feature]
    mean = np.mean(vals)
    mode = stats.mode(vals, keepdims=False).mode
    median = np.median(vals)
    std = np.std(vals, ddof=1)
    sem = stats.sem(vals)
    ci = stats.t.interval(0.95, len(vals)-1, loc=mean, scale=sem)
    print(f"\n{feature}:")
    print(f"  Mean: {mean:.3f}")
    print(f"  Mode: {float(mode):.3f}")
    print(f"  Median: {median:.3f}")
    print(f"  Std Dev: {std:.3f}")
    print(f"  Std Error: {sem:.3f}")
    print(f"  95% Confidence Interval: [{ci[0]:.3f}, {ci[1]:.3f}]")
# Step 3: Correlation coefficients and plot heatmap
corr = df.iloc[:, :-1].corr()
print("\nCorrelation coefficients between features:")
print(corr)
plt.figure(figsize=(6, 5))
