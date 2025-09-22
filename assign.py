# Tast 1 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load dataset
iris = load_iris(as_frame=True)
df = iris.frame   # Convert to pandas DataFrame

# Display first few rows
print(df.head())

# Check structure
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Clean dataset (if needed)
df = df.dropna()

# Task 2
# Basic statistics
print(df.describe())

# Grouping: mean petal length by species
grouped = df.groupby("target")["petal length (cm)"].mean()
print(grouped)



# 3. Data Visualization
# Line Chart
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt.title("Sepal & Petal Length Trend")
plt.xlabel("Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

# Bar Chart
sns.barplot(x="target", y="petal length (cm)", data=df, estimator="mean", ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species (0=Setosa, 1=Versicolor, 2=Virginica)")
plt.ylabel("Mean Petal Length (cm)")
plt.show()

# Histogram
sns.histplot(df["sepal length (cm)"], bins=15, kde=True)
plt.title("Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter PLot
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="target", data=df)
plt.title("Sepal vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
