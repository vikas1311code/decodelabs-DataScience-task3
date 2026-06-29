# 🛍️ Customer Segmentation using PCA & K-Means Clustering

A complete **Unsupervised Machine Learning** project that segments retail customers into meaningful groups using **Principal Component Analysis (PCA)** and **K-Means Clustering**. The project transforms raw customer behavior and demographic data into actionable business personas that can be used for targeted marketing and customer relationship strategies.

---

## 📌 Project Overview

Customer segmentation is one of the most important applications of unsupervised learning in business analytics. This project demonstrates an end-to-end machine learning pipeline that:

* Cleans and standardizes customer data
* Reduces dimensionality using PCA
* Determines the optimal number of clusters
* Segments customers using K-Means
* Converts clusters into business-friendly customer personas

The final output helps businesses understand different customer groups and create personalized marketing strategies.

---

# 📂 Project Structure

```
Customer-Segmentation/
│
├── data_preprocessing.py
├── customer_segmentation_pca_kmeans.py
├── raw_customer_data.csv
├── final_segmented_customers.csv
├── customer_persona_summary.csv
├── 01_pca_variance.png
├── 02_elbow_method.png
├── 03_silhouette_scores.png
├── 04_cluster_scatter.png
├── requirements.txt
└── README.md
```

---

# 📁 Files Included

| File                                  | Description                                                         |
| ------------------------------------- | ------------------------------------------------------------------- |
| `data_preprocessing.py`               | Generates or loads the customer dataset                             |
| `customer_segmentation_pca_kmeans.py` | Complete ML pipeline (Scaling → PCA → K-Means → Persona Generation) |
| `raw_customer_data.csv`               | Raw dataset containing customer information                         |
| `final_segmented_customers.csv`       | Final dataset with assigned cluster labels                          |
| `customer_persona_summary.csv`        | Average profile of each customer segment                            |
| `01_pca_variance.png`                 | PCA Explained Variance Curve                                        |
| `02_elbow_method.png`                 | Elbow Method visualization                                          |
| `03_silhouette_scores.png`            | Silhouette Score comparison                                         |
| `04_cluster_scatter.png`              | Customer clusters in PCA space                                      |

---

# 🧠 Machine Learning Workflow

## 1️⃣ Data Standardization

All numerical features are standardized using **StandardScaler** to ensure every feature contributes equally during distance calculations.

---

## 2️⃣ Dimensionality Reduction (PCA)

Principal Component Analysis (PCA) is applied to reduce the original feature space while preserving **95% of the total variance**.

Benefits:

* Faster computation
* Reduced noise
* Better visualization
* Lower dimensional representation

---

## 3️⃣ Customer Clustering (K-Means)

The optimal number of clusters is determined using two complementary approaches:

### 📉 Elbow Method

* Calculates Within Cluster Sum of Squares (WCSS)
* Finds the point where adding more clusters provides minimal improvement

### 📊 Silhouette Analysis

* Measures cluster cohesion and separation
* Higher score indicates better-defined clusters
* Used to select the final optimal value of **K**

---

## 4️⃣ Business Persona Generation

After clustering, the average characteristics of each cluster are analyzed to generate meaningful customer personas based on:

* Age
* Annual Income
* Spending Score
* Purchase Frequency
* Discount Usage
* Customer Tenure
* Satisfaction Rating
* Gender Distribution

Example personas include:

* 💎 High-Value Trendsetters
* 💰 Affluent Conservatives
* 🛒 Budget-Conscious Explorers
* 🎯 Loyal Regular Customers

---

# 📊 Results

The project automatically generates:

* ✅ Optimal Number of Clusters
* ✅ Silhouette Score
* ✅ Customer Cluster Labels
* ✅ PCA Visualization
* ✅ Business Persona Summary
* ✅ Cluster-wise Customer Statistics

---

# 📈 Output Visualizations

The following graphs are automatically generated:

* 📌 PCA Explained Variance
* 📌 Elbow Method Curve
* 📌 Silhouette Score Comparison
* 📌 Customer Cluster Scatter Plot

---

# 🚀 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

---

# ▶️ Installation

```bash
git clone https://github.com/vikas1311code/decodelabs-DataScience-task3.git

cd decodelabs-DataScience-task3

pip install -r requirements.txt
```

---

# ▶️ Run the Project

Generate dataset

```bash
python data_preprocessing.py
```

Run the complete customer segmentation pipeline

```bash
python customer_segmentation_pca_kmeans.py
```

---

# 🎯 Skills Demonstrated

* Unsupervised Machine Learning
* Feature Engineering
* Data Standardization
* Principal Component Analysis (PCA)
* K-Means Clustering
* Cluster Validation
* Data Visualization
* Business Analytics
* Customer Segmentation
* Marketing Intelligence

---

# 🔮 Future Improvements

* DBSCAN Clustering
* Hierarchical Clustering
* Interactive Dashboard using Streamlit
* Automatic Persona Naming using AI
* Real-world Retail Dataset Integration

---

# 👨‍💻 Author

**Vikas Pandey**

B.Tech CSE • IIIT Manipur

GitHub: https://github.com/vikas1311code

---

⭐ If you found this project useful, consider giving the repository a **Star**.
