# DecodeLabs Industrial Training Kit — Data Science Project 3
## Unsupervised Learning: Customer Segmentation

### 🎯 Goal
Use distance-based algorithms to discover hidden mathematical groupings in unlabeled retail
customer data, reduce dimensionality with PCA, and translate the resulting clusters into
actionable business personas.

---

### 📁 Files in this submission

| File | Description |
|---|---|
| `data_preprocessing.py` | Generates/loads the raw customer dataset (24 numeric behavioral + demographic features) |
| `customer_segmentation_pca_kmeans.py` | Full pipeline: Scale → PCA → Elbow/Silhouette → K-Means → Persona translation |
| `raw_customer_data.csv` | Input dataset (1200 customers, 26 columns) |
| `final_segmented_customers.csv` | Output dataset with assigned `Cluster` label per customer |
| `customer_persona_summary.csv` | Aggregated persona matrix (mean profile per cluster) |
| `01_pca_variance.png` | Cumulative explained variance vs number of PCA components (95% threshold) |
| `02_elbow_method.png` | WCSS vs K — used to visually identify the "elbow" |
| `03_silhouette_scores.png` | Silhouette Score vs K — used to mathematically confirm optimal K |
| `04_cluster_scatter.png` | Final clusters visualized in 2D PCA space |
| `README.md` | This file |

---

### 🏗️ Methodology (IPO Architecture)

**1. Scale (Input)**
All numeric features standardized using `StandardScaler` (z = (x − μ) / σ) so no single
high-magnitude feature (e.g. income) dominates the distance calculation.

**2. Compress (Process — PCA)**
Principal Component Analysis applied to reduce 24 features down to the number of components
needed to retain 95% cumulative explained variance. A separate 2-component PCA projection is
also generated purely for visualization.

**3. Cluster (Process — K-Means)**
- **Elbow Method**: K-Means run for K = 2 to 10, plotting WCSS (Within-Cluster Sum of Squares)
  to find the point of diminishing returns.
- **Silhouette Score**: Computed for each K to mathematically validate cluster cohesion and
  separation. Optimal K selected as the value maximizing the silhouette score.
- Final K-Means model fit using the optimal K.

**4. Translate (Output — Personas)**
Cluster centroids and per-cluster feature averages mapped back to human-readable terms
(age, income, spending score, tenure, satisfaction, etc.) to produce actionable business
personas with suggested marketing actions.

---

### 📊 Key Results

- **Optimal number of clusters (K)**: selected via highest Silhouette Score (see
  `03_silhouette_scores.png`), cross-validated against the elbow bend in
  `02_elbow_method.png`.
- **Final Silhouette Score**: printed in script output — confirms cluster separation quality.
- **Personas**: See `customer_persona_summary.csv` for full numeric breakdown of each segment
  (average age, income, spending score, purchase frequency, discount usage, tenure,
  satisfaction, gender split) — used to assign each cluster a business-friendly label
  (e.g. "Affluent Conservatives", "High-Value Trendsetters", "Budget-Conscious Explorers").

---

### ▶️ How to Run

```bash
pip install pandas numpy scikit-learn matplotlib

python data_preprocessing.py        # generates raw_customer_data.csv
python customer_segmentation_pca_kmeans.py   # runs full PCA + K-Means pipeline, saves plots & outputs
```

---

### 🧠 Key Skills Demonstrated
- Feature scaling / standardization
- Dimensionality reduction (PCA, explained variance analysis)
- K-Means clustering & distance metrics
- Cluster validation (Elbow Method, Silhouette Score)
- Business intelligence translation (cluster → persona → marketing action)

---

**Batch:** 2026 | **Powered by:** DecodeLabs Industrial Training Kit