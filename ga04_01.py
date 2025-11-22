import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the data
column_names = ['letter', 'x-box', 'y-box', 'width', 'height', 'onpix', 'x-bar', 'y-bar',
                'x2bar', 'y2bar', 'xybar', 'x2ybr', 'xy2br', 'x-ege', 'xegvy', 'y-ege', 'yegvx']
df = pd.read_csv(r"C:\Users\Grace\Desktop\FL25\CSE 5104\Group activity\GA 04\letter+recognition\letter-recognition.data", header=None, names=column_names)

# 2. Feature scaling (drop the label column)
features = df.drop('letter', axis=1)
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# 3. Apply KMeans clustering (you can adjust the number of clusters)
k = 26  # Assuming 26 clusters for 26 letters
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(scaled_features)

# 4. Add the cluster labels back to the original DataFrame
df['cluster'] = clusters

# 5. Visualization: reduce to 2D using PCA for plotting
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_features)

df['pca1'] = pca_result[:, 0]
df['pca2'] = pca_result[:, 1]

plt.figure(figsize=(10, 8))
sns.scatterplot(data=df, x='pca1', y='pca2', hue='cluster', palette='tab20', legend=False)
plt.title('K-Means Clustering of Letter Recognition Data (k=26)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.show()
