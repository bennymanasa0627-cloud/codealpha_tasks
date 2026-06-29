# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import Iris dataset
from sklearn.datasets import load_iris

# Load the dataset
iris = load_iris()

# Convert dataset to DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add species column
df['species'] = iris.target
df['species'] = df['species'].replace(
    [0, 1, 2],
    iris.target_names
)

# Display first 5 rows
print(df.head())
# Visualize the data
sns.pairplot(df, hue='species')

# Show the graph
plt.show()
