# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations

Segment e-commerce customers with RFM analysis and KMeans, and recommend similar products with item-based collaborative filtering. Both are served through a Streamlit app.

## Features
- **Customer segmentation:** enter Recency, Frequency and Monetary values to get a segment: High-Value, Regular, Occasional or At-Risk.
- **Product recommendation:** enter a product name to get the 5 most similar products. Partial or misspelled names are matched.

## Dataset
Online retail transactions (541,909 rows, 8 columns) from December 2022 to December 2023: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country.
After cleaning, 392,692 rows and 4,338 customers remain.

## Method
1. **Cleaning:** removed rows with missing CustomerID, cancelled invoices (InvoiceNo starting with `C`), zero or negative quantity or price, and exact duplicates.
2. **EDA:** transactions by country, top products, monthly revenue, spend distributions, RFM distributions.
3. **RFM features:** Recency (days since last purchase), Frequency (distinct invoices), Monetary (total spend).
4. **Clustering:** log transform, then StandardScaler. Elbow and silhouette for k = 2 to 8, and KMeans compared with Hierarchical and DBSCAN. KMeans with k = 4 was saved.
5. **Recommendation:** CustomerID by Description purchase matrix, cosine similarity between products, top 5 returned.

## Results
| Segment | Customers | Avg. recency (days) | Avg. frequency | Avg. monetary |
|---|---|---|---|---|
| High-Value | 685 | 10 | 14.0 | 8,290 |
| Regular | 1,203 | 68 | 4.2 | 1,830 |
| Occasional | 808 | 17 | 2.1 | 540 |
| At-Risk | 1,642 | 179 | 1.3 | 348 |

| Algorithm (4 clusters) | Silhouette |
|---|---|
| KMeans | 0.336 |
| Hierarchical | 0.252 |
| DBSCAN | 0.295 (2 clusters, 97 noise points) |

**Notes:**
- Silhouette is highest at k = 2 (0.43). k = 4 was chosen to match the four business segments.
- "Occasional" customers bought recently but rarely and spend little, so they are best read as new or light buyers.

## Project structure
```
├── app.py                    # Streamlit frontend
├── backend.py                # model loading, prediction, recommendation logic
├── Shopper_Spectrum.ipynb    # full analysis and model training
├── models/                   # saved scaler, KMeans, similarity data, customer segments
├── data/online_retail.csv    # dataset
├── requirements.txt
└── LICENSE
```

## Run locally
Requires Python 3.11 or newer.
```bash
git clone https://github.com/<your-username>/shopper-spectrum.git
cd shopper-spectrum
pip install -r requirements.txt
streamlit run app.py
```
To retrain, run all cells in `Shopper_Spectrum.ipynb`. It rewrites the files in `models/`.

## Tech stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit.

## License
MIT
