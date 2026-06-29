"""
Project 3: Unsupervised Learning - Customer Segmentation
IPO Architecture: Scale -> Compress (PCA) -> Cluster (K-Means) -> Translate (Personas)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------
# 0. LOAD DATA
# ---------------------------------------------------------
df = pd.read_csv('/home/claude/proj3/retail_customers.csv')
print("Dataset shape:", df.shape)

# Keep ID/Gender aside; use only numeric behavioral features for clustering
id_col = df['CustomerID']
gender_col = df['Gender']
features = df.drop(columns=['CustomerID', 'Gender'])
print(f"Number of numeric features used: {features.shape[1]}")

# ---------------------------------------------------------
# 1. SCALE (Standardization)
# ---------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# ---------------------------------------------------------
# 2. COMPRESS (PCA) -> reduce 24 features to components explaining 95% variance
# ---------------------------------------------------------
pca_full = PCA().fit(X_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_components_95 = np.argmax(cum_var >= 0.95) + 1
print(f"Components needed for 95% variance: {n_components_95}")

plt.figure(figsize=(7, 5))
plt.plot(range(1, len(cum_var)+1), cum_var, marker='o')
plt.axhline(0.95, color='orange', linestyle='--', label='95% threshold')
plt.axvline(n_components_95, color='red', linestyle='--', label=f'n={n_components_95}')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA: Cumulative Explained Variance')
plt.legend()
plt.tight_layout()
plt.savefig('/home/claude/proj3/01_pca_variance.png', dpi=120)
plt.close()

# Use 2 components for visualization-friendly clustering (also keep 95% version)
pca_2d = PCA(n_components=2, random_state=42)
X_pca_2d = pca_2d.fit_transform(X_scaled)

pca_full95 = PCA(n_components=n_components_95, random_state=42)
X_pca_full = pca_full95.fit_transform(X_scaled)

# ---------------------------------------------------------
# 3. CLUSTER (K-Means) - Elbow Method + Silhouette Score
# ---------------------------------------------------------
K_range = range(2, 11)
wcss = []
sil_scores = []

for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = km.fit_predict(X_pca_full)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca_full, labels))

# Elbow plot
plt.figure(figsize=(7, 5))
plt.plot(list(K_range), wcss, marker='o')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.title('Elbow Method')
plt.tight_layout()
plt.savefig('/home/claude/proj3/02_elbow_method.png', dpi=120)
plt.close()

# Silhouette plot
plt.figure(figsize=(7, 5))
plt.plot(list(K_range), sil_scores, marker='o', color='green')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score vs K')
plt.tight_layout()
plt.savefig('/home/claude/proj3/03_silhouette_scores.png', dpi=120)
plt.close()

best_k = list(K_range)[int(np.argmax(sil_scores))]
print(f"WCSS per K: {dict(zip(K_range, [round(w,1) for w in wcss]))}")
print(f"Silhouette per K: {dict(zip(K_range, [round(s,3) for s in sil_scores]))}")
print(f"Optimal K (by silhouette): {best_k}")

# ---------------------------------------------------------
# 4. FINAL CLUSTERING with optimal K
# ---------------------------------------------------------
final_km = KMeans(n_clusters=best_k, init='k-means++', n_init=10, random_state=42)
cluster_labels = final_km.fit_predict(X_pca_full)
df['Cluster'] = cluster_labels

final_sil = silhouette_score(X_pca_full, cluster_labels)
print(f"Final Silhouette Score (K={best_k}): {final_sil:.3f}")

# 2D visualization of clusters
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], c=cluster_labels, cmap='tab10', alpha=0.7)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title(f'Customer Segments in PCA Space (K={best_k})')
plt.legend(*scatter.legend_elements(), title="Cluster")
plt.tight_layout()
plt.savefig('/home/claude/proj3/04_cluster_scatter.png', dpi=120)
plt.close()

# ---------------------------------------------------------
# 5. TRANSLATE -> Persona Matrix (human-readable cluster profiles)
# ---------------------------------------------------------
profile_cols = ['Age', 'AnnualIncome', 'SpendingScore', 'AnnualSpend',
                 'PurchaseFrequencyPerMonth', 'DiscountUsagePct',
                 'CustomerTenureYears', 'SatisfactionScore']

persona_table = df.groupby('Cluster')[profile_cols].mean().round(1)
persona_table['Count'] = df.groupby('Cluster').size()
persona_table['PctFemale'] = (df.groupby('Cluster')['Gender']
                               .apply(lambda x: (x == 'Female').mean() * 100)).round(1)

print("\n=== PERSONA MATRIX ===")
print(persona_table)

persona_table.to_csv('/home/claude/proj3/persona_matrix.csv')
df.to_csv('/home/claude/proj3/clustered_customers.csv', index=False)

print("\nFiles saved: 01_pca_variance.png, 02_elbow_method.png, "
      "03_silhouette_scores.png, 04_cluster_scatter.png, "
      "persona_matrix.csv, clustered_customers.csv")