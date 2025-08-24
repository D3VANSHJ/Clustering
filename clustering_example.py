# clustering_example.py
# Simple KMeans Clustering
# Group customers based on Age and Spending Score

import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Sample customer data: [Age, Spending Score]
X = np.array([
    [25, 60],
    [30, 55],
    [22, 40],
    [35, 70],
    [40, 65],
    [28, 50]
])

# Create KMeans model (2 clusters)
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_
print("Cluster labels for each customer:", labels)

# Plot the clusters
plt.scatter(X[:,0], X[:,1], c=labels, cmap='rainbow')
plt.xlabel("Age")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.show()
