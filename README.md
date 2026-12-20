# 𝗛𝗼𝘂𝘀𝗲 𝗣𝗿𝗶𝗰𝗲 𝗣𝗿𝗲𝗱𝗶𝗰𝘁𝗶𝗼𝗻 — 𝗔𝗺𝗲𝘀 𝗛𝗼𝘂𝘀𝗶𝗻𝗴 𝗗𝗮𝘁𝗮𝘀𝗲𝘁

An end-to-end supervised machine learning regression project that predicts residential property sale prices in **Ames, Iowa** using Python, `pandas`, and `scikit-learn`.

---

## 𝗣𝗿𝗼𝗷𝗲𝗰𝘁 𝗢𝘃𝗲𝗿𝘃𝗶𝗲𝘄

This project builds and evaluates regression models to predict house sale prices (`SalePrice`) from structural, spatial, and categorical property attributes. Beyond baseline modeling, the primary focus is diagnosing **overfitting** in high-dimensional encoded data and resolving it through **L2 regularization (Ridge Regression)**.

---

## 𝗧𝗲𝗰𝗵 𝗦𝘁𝗮𝗰𝗸

| Category | Tools & Libraries |
| :--- | :--- |
| **Environment** | Google Colab |
| **Language** | Python |
| **Data Analysis** | `pandas`, `numpy` |
| **Visualization** | `matplotlib`, `seaborn` |
| **Modeling & Evaluation** | `scikit-learn` (`LinearRegression`, `Ridge`, `train_test_split`, `mean_absolute_error`, `r2_score`) |

---

## 𝗗𝗮𝘁𝗮𝘀𝗲𝘁

* **Name:** Ames Housing Dataset — [House Prices: Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
* **Target Variable:** `SalePrice` (USD)

---

## 𝗠𝗲𝘁𝗵𝗼𝗱𝗼𝗹𝗼𝗴𝘆

1. **Data Cleaning** — Handled missing values across numeric and categorical features to prepare a clean modeling dataset.
2. **Exploratory Data Analysis (EDA)** — Evaluated relationships between key features (such as `GrLivArea` and `OverallQual`) and `SalePrice` using scatter plots, boxplots, and correlation heatmaps.
3. **Feature Engineering** — Applied **One-Hot Encoding** (`pd.get_dummies(df, drop_first=True)`) to convert categorical variables into numeric features, expanding the input space to approximately 250 columns.
4. **Baseline Modeling** — Established benchmark performance using standard `LinearRegression` on 5 core features, then expanded to all numeric features.
5. **Overfitting Diagnosis** — Introducing ~250 One-Hot Encoded features lowered the Mean Absolute Error (MAE) but caused plain `LinearRegression` to assign extreme weights to rare categories. This produced a worst-case prediction error of **$747,617.59** and reduced **R² to 0.65**.
6. **Regularization (Final Model)** — Replaced standard `LinearRegression` with **Ridge Regression (`alpha=10`)** to penalize large coefficients, stabilize predictions, and improve generalization on unseen test data.

---

## 𝗥𝗲𝘀𝘂𝗹𝘁𝘀

| Model | MAE (USD) | R² Score | Max Single Error (USD) |
| :--- | :---: | :---: | :---: |
| Linear Regression (5 Baseline Features) | $25,284.81 | 0.79 | — |
| Linear Regression (All Numeric Features) | $23,000.03 | 0.82 | — |
| Linear Regression (One-Hot Encoded) | $20,384.19 | 0.65 | $747,617.59 |
| **Ridge Regression (`alpha=10`) — Final** | **$18,540.91** | **0.88** | **$241,443.31** |

### 𝗞𝗲𝘆 𝗙𝗶𝗻𝗱𝗶𝗻𝗴𝘀
* **Error Reduction:** Decreased MAE by **~$6,744 per house** compared to the initial baseline.
* **Outlier Control:** Reduced the maximum single prediction error by over **$506,000** compared to unregularized Linear Regression.
* **Variance Explained:** Achieved an **R² score of 0.88**, accounting for 88% of the variance in unseen test house prices.

---

## 𝗨𝘀𝗮𝗴𝗲

1. Open `House_Price_Prediction_Linear_Ridge.ipynb` in Google Colab or Jupyter Notebook.
2. Upload the Kaggle `train.csv` dataset (or connect via Google Drive).
3. Run all cells sequentially to reproduce preprocessing, visualizations, model training, and evaluation metrics.

---

## 𝗙𝘂𝘁𝘂𝗿𝗲 𝗪𝗼𝗿𝗸

* Evaluate **Lasso Regression** for automated feature selection.

---

## 𝗔𝘂𝘁𝗵𝗼𝗿

**Salam**  
Machine Learning Enthusiast | Aspiring GenAI Engineer
