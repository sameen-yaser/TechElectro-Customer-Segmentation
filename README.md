# TechElectro Customer Segmentation

Customer segmentation for a fictional electronics retailer, TechElectro Inc., using **K-means clustering**, with an interactive **Streamlit dashboard** for exploring the segments.

## Dataset
A synthetic dataset of 500 customers, generated in the notebook for this exercise (`TechElectro_Customer_Data.csv`):
- Age, gender, marital status
- Annual income (USD)
- Total purchases
- Preferred category (Electronics / Appliances)

## Approach
1. **Data cleaning:** checked for missing values and duplicates.
2. **Preprocessing:** label-encoded categorical columns and standardised numeric features (`StandardScaler`).
3. **Exploratory analysis:** distributions of age, income and purchase frequency.
4. **Segmentation:** chose the number of clusters with the **elbow method**, then applied K-means (k = 3) on age, annual income and total purchases.
5. **Dashboard:** a Streamlit app (`dashboard.py`) that shows the raw data and visualises customer segments by income and purchases.

## Tech stack
Python · scikit-learn · pandas · Matplotlib · Seaborn · Streamlit

## How to run
```bash
pip install pandas scikit-learn matplotlib seaborn streamlit
streamlit run dashboard.py
```
The full analysis is in `EDA.ipynb`.

## Next steps
- Validate the number of clusters with silhouette scores as well as the elbow method.
- Profile each segment (average income, purchases, preferred category) and turn the profiles into targeted marketing actions.
- Use the same scaled features in the dashboard as in the notebook, so the segments match.
