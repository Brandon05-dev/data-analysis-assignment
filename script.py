#!/usr/bin/env python3
"""
Iris Dataset Analysis Script
============================
This script analyzes the famous Iris dataset using pandas for data manipulation
and matplotlib/seaborn for visualization.

Author: GitHub Copilot
Date: September 3, 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=" * 60)
print("IRIS DATASET ANALYSIS")
print("=" * 60)

# 1. Load the Iris dataset
print("\n1. Loading the Iris dataset...")
iris = load_iris()
print("✓ Dataset loaded successfully!")

# 2. Convert to pandas DataFrame and add species column
print("\n2. Converting to pandas DataFrame...")
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
print("✓ DataFrame created with species column added!")

# 3. Display basic information about the dataset
print("\n3. Dataset Overview:")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nData types:")
print(df.dtypes)

print("\nChecking for missing values:")
missing_values = df.isnull().sum()
print(missing_values)
if missing_values.sum() == 0:
    print("✓ No missing values found!")

# 4. Clean the dataset (handle missing values if any)
print("\n4. Data Cleaning:")
if df.isnull().sum().sum() > 0:
    print("Filling missing values with mean...")
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())
    print("✓ Missing values handled!")
else:
    print("✓ No cleaning needed - dataset is already clean!")

# 5. Compute descriptive statistics
print("\n5. Descriptive Statistics for Numerical Columns:")
numeric_stats = df.describe()
print(numeric_stats)

# 6. Group by species and calculate mean values
print("\n6. Mean Values by Species:")
species_means = df.groupby('species').mean()
print(species_means)

# 7. Create visualizations
print("\n7. Creating visualizations...")

# Set up the figure with subplots
fig = plt.figure(figsize=(15, 12))

# a) Line chart showing sepal and petal length trends over samples
plt.subplot(2, 2, 1)
sample_indices = range(len(df))
plt.plot(sample_indices, df['sepal length (cm)'], label='Sepal Length', linewidth=1.5, alpha=0.7)
plt.plot(sample_indices, df['petal length (cm)'], label='Petal Length', linewidth=1.5, alpha=0.7)
plt.title('Sepal and Petal Length Trends Over Samples', fontsize=12, fontweight='bold')
plt.xlabel('Sample Index')
plt.ylabel('Length (cm)')
plt.legend()
plt.grid(True, alpha=0.3)

# b) Bar chart showing average petal length per species
plt.subplot(2, 2, 2)
avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
bars = plt.bar(avg_petal_length.index, avg_petal_length.values, 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
plt.title('Average Petal Length by Species', fontsize=12, fontweight='bold')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.xticks(rotation=45)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{height:.2f}', ha='center', va='bottom', fontweight='bold')

# c) Histogram of sepal width
plt.subplot(2, 2, 3)
plt.hist(df['sepal width (cm)'], bins=20, color='#96CEB4', alpha=0.7, edgecolor='black')
plt.title('Distribution of Sepal Width', fontsize=12, fontweight='bold')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# Add vertical line for mean
mean_sepal_width = df['sepal width (cm)'].mean()
plt.axvline(mean_sepal_width, color='red', linestyle='--', linewidth=2, 
            label=f'Mean: {mean_sepal_width:.2f} cm')
plt.legend()

# d) Scatter plot of sepal length vs petal length colored by species
plt.subplot(2, 2, 4)
species_colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                c=species_colors[species], label=species, alpha=0.7, s=50)

plt.title('Sepal Length vs Petal Length by Species', fontsize=12, fontweight='bold')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.grid(True, alpha=0.3)

# Adjust layout and save
plt.tight_layout()
plt.savefig('/home/brandon/Desktop/iris_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 8. Additional detailed visualization using seaborn
print("\nCreating additional seaborn visualizations...")
fig2, axes = plt.subplots(2, 2, figsize=(15, 10))

# Correlation heatmap
correlation_matrix = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, ax=axes[0,0])
axes[0,0].set_title('Feature Correlation Heatmap', fontweight='bold')

# Box plot for all features by species
df_melted = df.melt(id_vars='species', var_name='feature', value_name='value')
numeric_features = df_melted[df_melted['feature'] != 'species']
sns.boxplot(data=numeric_features, x='feature', y='value', hue='species', ax=axes[0,1])
axes[0,1].set_title('Feature Distributions by Species', fontweight='bold')
axes[0,1].tick_params(axis='x', rotation=45)

# Pair plot (subset)
sns.scatterplot(data=df, x='sepal length (cm)', y='sepal width (cm)', 
                hue='species', ax=axes[1,0])
axes[1,0].set_title('Sepal Length vs Sepal Width', fontweight='bold')

# Violin plot
sns.violinplot(data=df, x='species', y='petal width (cm)', ax=axes[1,1])
axes[1,1].set_title('Petal Width Distribution by Species', fontweight='bold')

plt.tight_layout()
plt.savefig('/home/brandon/Desktop/iris_detailed_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 9. Print key findings and observations
print("\n" + "=" * 60)
print("KEY FINDINGS AND OBSERVATIONS")
print("=" * 60)

print(f"\n📊 DATASET OVERVIEW:")
print(f"   • Total samples: {len(df)}")
print(f"   • Features: {len(df.columns)-1} numerical + 1 categorical")
print(f"   • Species: {df['species'].nunique()} ({', '.join(df['species'].unique())})")
print(f"   • Samples per species: {df['species'].value_counts().iloc[0]} each")

print(f"\n🔍 STATISTICAL INSIGHTS:")
print(f"   • Sepal Length: {df['sepal length (cm)'].min():.1f} - {df['sepal length (cm)'].max():.1f} cm")
print(f"   • Sepal Width:  {df['sepal width (cm)'].min():.1f} - {df['sepal width (cm)'].max():.1f} cm")
print(f"   • Petal Length: {df['petal length (cm)'].min():.1f} - {df['petal length (cm)'].max():.1f} cm")
print(f"   • Petal Width:  {df['petal width (cm)'].min():.1f} - {df['petal width (cm)'].max():.1f} cm")

print(f"\n🌸 SPECIES CHARACTERISTICS:")
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    avg_petal_len = species_data['petal length (cm)'].mean()
    avg_sepal_len = species_data['sepal length (cm)'].mean()
    print(f"   • {species.capitalize()}: Avg petal length = {avg_petal_len:.2f} cm, "
          f"Avg sepal length = {avg_sepal_len:.2f} cm")

print(f"\n📈 CORRELATIONS:")
corr_petal = df['petal length (cm)'].corr(df['petal width (cm)'])
corr_sepal = df['sepal length (cm)'].corr(df['sepal width (cm)'])
print(f"   • Petal length & width correlation: {corr_petal:.3f} (Strong positive)")
print(f"   • Sepal length & width correlation: {corr_sepal:.3f}")

print(f"\n🎯 KEY OBSERVATIONS:")
print("   • Setosa has the smallest petals but largest sepal width")
print("   • Virginica has the largest petals and sepals overall")
print("   • Versicolor shows intermediate characteristics")
print("   • Petal measurements are more discriminative than sepal measurements")
print("   • Strong positive correlation between petal length and width")
print("   • The dataset is perfectly balanced with 50 samples per species")

print(f"\n📁 VISUALIZATIONS SAVED:")
print("   • iris_analysis.png - Main analysis plots")
print("   • iris_detailed_analysis.png - Detailed seaborn visualizations")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE! ✅")
print("=" * 60)