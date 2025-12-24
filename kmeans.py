# 6️⃣ K-Means – Customer Segmentation for Marketing
# Real-time problem

# Marketing team wants:

# “Group customers into segments so we can send different campaigns to high-value vs low-value users.”

# No labels → unsupervised → ✅ K-means.
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

# Each row: [monthly_spend, visits_per_month]
X = np.array([
    [50, 2],
    [60, 3],
    [55, 2],
    [500, 15],
    [520, 16],
    [480, 14],
    [150, 5],
    [160, 6],
    [140, 4],
])

# 1) Split into train and test
X_train, X_test = train_test_split(X, test_size=0.3, random_state=42)

# 2) Fit KMeans only on TRAIN data
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_train)

print("Cluster centers (from train data):")
print(kmeans.cluster_centers_)

# 3) See cluster labels for TRAIN customers
print("\nTrain set cluster labels:", kmeans.labels_)

# 4) Predict clusters for TEST customers
test_labels = kmeans.predict(X_test)
print("\nTest customers:")
print(X_test)
print("Test set cluster labels:", test_labels)

# 5) New customer – also goes through predict()
new_customer = np.array([[400, 10]])
print("\nNew customer cluster:", kmeans.predict(new_customer)[0])


What are we doing here?

train_test_split(...)
We train K-Means on part of the data (train) and then see how it groups new/unseen customers (test, new_customer).

kmeans.fit(X_train)
# Learns cluster centers (like “typical low spender”, “typical high spender”) from training customers.

# kmeans.predict(X_test)
# Assigns each new/test customer to the closest cluster center.

# In unsupervised learning there is no y (no “true label”), so we’re not checking accuracy like classification, but we still use split to:

# avoid using all data to learn and test on same points

# simulate “new customers coming tomorrow” and see which group they fall into.

# 2️⃣ Why is K-Means used here?

# This problem is:

# “Group customers into segments so we can send different campaigns to high-value vs low-value users.”

# Key points:

# We don’t have labels like:

# “Customer is GOLD”

# “Customer is SILVER”

# “Customer is BRONZE”

# We only have features like:

# monthly spending

# number of visits per month

# So:

# This is not classification (no 0/1 or GOLD/SILVER ready).

# It is unsupervised → we want the algorithm to discover natural groups.

# K-Means is perfect here because it:

# Groups similar customers together

# Customers who spend low and visit rarely → one cluster

# Customers who spend medium and visit sometimes → second cluster

# Customers who spend a lot and visit often → third cluster

# Gives you cluster centers, which you can interpret as:

# Cluster 0 → “Low value customers”

# Cluster 1 → “Medium value customers”

# Cluster 2 → “High value customers”

# Then marketing can do:

# High-value cluster → premium offers, loyalty rewards

# Medium → growth offers, discounts to increase visits

# Low → awareness campaigns, basic promotions

# So K-Means is used here because:

# ✅ We don’t know the groups beforehand.

# ✅ We just want the algorithm to find natural segments based on behavior.

# ✅ It’s simple, fast, and a very common first choice for customer segmentation.