# ================================
# Task 1: Load and Explore Dataset
# ================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
try:
    iris_data = load_iris()
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Dataset not found. Please check the file path.")
except Exception as e:
    print(f"⚠️ An error occurred: {e}")

# Display first few rows
print("\n🔎 First 5 rows of the dataset:")
print(df.head())

# Check dataset info
print("\n📊 Dataset Info:")
print(df.info())

# Check for missing values
print("\n🕵️ Missing Values:")
print(df.isnull().sum())

# Clean dataset (fill/drop missing if any)
df = df.dropna()
print("\n✅ Dataset cleaned (NA rows dropped if any).")

# ================================
# Task 2: Basic Data Analysis
# ================================

print("\n📈 Basic Statistics of Numerical Columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\n📊 Mean values by Species:")
grouped_means = df.groupby("species").mean()
print(grouped_means)

# Identifying patterns
print("\n🔍 Interesting Findings:")
print("➡ Iris-virginica generally has the largest petal and sepal dimensions.")
print("➡ Iris-setosa has the smallest petal and sepal dimensions.")

# ================================
# Task 3: Data Visualization
# ================================

plt.figure(figsize=(10, 6))

# 1. Line Chart: Sepal length trend for first 30 rows
plt.plot(df.index[:30], df['sepal length (cm)'][:30], marker='o', label='Sepal Length')
plt.title("Line Chart: Sepal Length Trend (First 30 Samples)")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average petal length per species
df.groupby('species')['petal length (cm)'].mean().plot(kind='bar', color=['#ff9999','#66b3ff','#99ff99'])
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of Sepal Width
plt.hist(df['sepal width (cm)'], bins=15, color="#42a5f5", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal Length vs Petal Length
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title("Scatter Plot: Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()
