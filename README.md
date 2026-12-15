# 🏠 House Price Prediction & ML Deployment

An end-to-end Machine Learning project that analyzes housing data, compares regression models, segments properties using clustering, and deploys the final model as a web application [0.1.1, 0.1.2].

---

## 📊 Jupyter Notebook Breakdown (Cell-by-Cell)

### **Data Loading & Exploratory Analysis**
* **Cell 1 – Import Libraries:** Loads core data science (`numpy`, `pandas`), visualization (`matplotlib`, `seaborn`), and `scikit-learn` modules for preprocessing, regression, clustering, metrics, and feature importance [0.1.1].
* **Cell 2 – Load Dataset:** Reads `Housing.csv` into a DataFrame and previews the first 5 rows (`price`, `area`, `bedrooms`, `bathrooms`, `stories`, amenities, and `furnishingstatus`) [0.1.1].
* **Cell 3 – Dataset Inspection:** Checks dataset dimensions (`545 rows, 13 columns`), data types, missing values (`0` nulls), and statistical summaries (`df.describe()`) [0.1.1].
* **Cell 4 – Data Cleaning:** Creates a working copy of the DataFrame and removes any duplicate or missing records (`545 rows` retained) [0.1.1].
* **Cell 5 – Target Distribution Plot:** Plots a histogram with a KDE curve showing the right-skewed distribution of house prices [0.1.1].

### **Preprocessing & Model Benchmarking**
* **Cell 6 – Feature & Target Split:** Separates independent features (`X`) from the target variable (`y = price`) [0.1.1].
* **Cell 7 – Train-Test Split:** Splits data into 80% training (`436` samples) and 20% testing (`109` samples) with `random_state=42` [0.1.1].
* **Cell 8 – Preprocessing Pipeline:** Builds a `ColumnTransformer` that applies `StandardScaler` to numeric features and `OneHotEncoder` to categorical features [0.1.1].
* **Cell 9 – Train & Evaluate Models:** Trains **Linear Regression**, **Decision Tree**, and **Random Forest** pipelines, logging **MAE**, **RMSE**, and **R² Score** for each [0.1.1].
* **Cell 10 – Model Comparison Table:** Summarizes and sorts model performance by lowest RMSE (`Linear Regression` leads with `RMSE: 1,324,507` and `R2: 0.653`) [0.1.1].
* **Cell 11 – Error Comparison Chart:** Displays a bar chart comparing RMSE across all three algorithms [0.1.1].
* **Cell 12 – Select Best Model:** Automatically extracts the top-performing pipeline (`Linear Regression`) based on minimum RMSE [0.1.1].

### **Inference, Explainability & Clustering**
* **Cell 13 – Sample House Prediction:** Runs inference on a sample 3-BHK, 5,000 sq. ft. house, outputting an estimated price of `~6,561,253` [0.1.1].
* **Cell 14 – Permutation Feature Importance:** Computes feature importance on the test set, identifying `bathrooms`, `area`, `stories`, and `airconditioning` as the strongest price drivers [0.1.1].
* **Cell 15 & 16 – Feature Importance Visualization:** Plots a horizontal bar chart ranking all features by their impact on house price [0.1.1].
* **Cell 17 – K-Means Clustering:** Standardizes structural features (`area`, `bedrooms`, `bathrooms`, `stories`, `parking`) and segments houses into `3` clusters [0.1.1].
* **Cell 18 – Cluster Scatter Plot:** Visualizes property segments across `area` vs. `price` colored by cluster assignment [0.1.1].
* **Cell 19 – Summary Report:** Prints a formatted console summary of dataset size, best model, and evaluation metrics [0.1.1].

### **Production Model Export**
* **Cell 20 – Train & Save XGBoost Model:** Applies a log transformation (`np.log1p`) to `price`, trains an `XGBRegressor` pipeline (`500` estimators, `learning_rate=0.05`, `max_depth=4`), and serializes it to `house_price_xgb_model.pkl` via `joblib` [0.1.1, 0.1.2].

---

## 🚀 Web App Deployment Guide

### **Option A: Flask App on Render** *(Matches your open GeeksforGeeks tab)* [0.1.2]

1. **Project Structure**
   ```text
   ├── app.py
   ├── house_price_xgb_model.pkl
   ├── requirements.txt
   └── templates/
       └── index.html



2. Create app.py
Loads house_price_xgb_model.pkl, accepts form inputs via POST on /, converts inputs into a pandas.DataFrame, predicts log-price, and converts back with np.expm1().
3. Configure Dependencies (requirements.txt)bash
pip freeze > requirements.txt
echo "gunicorn==21.2.0" >> requirements.txt
Use code with caution.
4. Push to GitHub & Deploy on Render
	• Push your repository to GitHub.
	• On Render, select New + → Web Service and connect your repo.
	• Set Build Command: pip install -r requirements.txt
	• Set Start Command: gunicorn app:app
	• Choose the Free instance and click Deploy Web Service.

