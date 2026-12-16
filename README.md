# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations

**Domain:** E-Commerce and Retail Analytics · **Author:** Shaurya Jain

This project analyses a year of online retail transactions (541,909 rows, Dec 2022 – Dec 2023) to:

1. **Segment customers** with RFM analysis (Recency, Frequency, Monetary) and K-Means clustering into **High-Value, Regular, Occasional and At-Risk** customers.
2. **Recommend products** with item-based collaborative filtering (cosine similarity on a customer × product matrix).
3. **Serve both models in a Streamlit web app.**

## Key results

- After cleaning: 392,692 rows, 4,338 customers, 18,532 invoices, 3,665 products, 37 countries.
- **K-Means (k = 4)** was the best of the three models tried (K-Means, Agglomerative, DBSCAN): silhouette 0.3357, Davies-Bouldin 1.016, and stable on unseen customers (ARI 0.987).
- **High-Value customers are 16.0% of customers but bring 64.1% of revenue.**
- The recommender is **4.5× better** than recommending best-sellers (hit rate @10: 19.0% vs 4.2%).

## Files

| File | What it is |
|---|---|
| `Shopper_Spectrum_Shaurya_Jain.ipynb` | Full notebook: cleaning, 21 EDA charts, hypothesis tests, RFM clustering, recommender, saved models |
| `app.py` | Streamlit app |
| `models/kmeans_model.pkl` | Trained K-Means model |
| `models/rfm_scaler.pkl` | StandardScaler fitted on log(1 + RFM) |
| `models/segment_names.json` | Cluster number → segment label |
| `models/product_recommendations.json` | Top 10 similar products for each of 3,860 products |
| `requirements.txt` | Python packages for the app |

## Live app

👉 **https://shopper-spectrum-shaurya.streamlit.app**

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Tab 1 – Product Recommendation:** pick or type a product → **Get Recommendations** → 5 similar products.
**Tab 2 – Customer Segmentation:** enter Recency (days), Frequency (purchases) and Monetary (total spend) → **Predict Cluster** → segment label.

**Dataset:** `online_retail.csv`, provided with the project brief (not included here because of its size).
