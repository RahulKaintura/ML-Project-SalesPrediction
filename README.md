# Superstore Sales and Profit Prediction

A Google Colab project that explores retail order data from `Superstore.csv` and compares machine learning models for predicting profit or sales.

## What the notebook does

- Checks for missing values and duplicate rows, and summarizes sales, quantity, discount, and profit.
- Extracts the year, month, and day of the week from each order date.
- Visualizes average profit by category and region, discount versus profit, and correlations between numeric variables.
- Predicts an exact profit or sales value with regression and a **Low**, **Medium**, or **High** band with classification.
- Summarizes total sales, total profit, quantity sold, and profit margin by product subcategory.

## Models

| Model family | Regression | Classification |
| --- | --- | --- |
| Linear | Linear Regression | Logistic Regression |
| Decision Tree | Decision Tree Regressor | Decision Tree Classifier |
| Random Forest | Random Forest Regressor | Random Forest Classifier |

The notebook uses an 80/20 train–test split with `random_state=42`. Scikit-learn pipelines one-hot encode categorical features and standardize numeric features for classification. The classification cutoffs come from the 33rd and 67th percentiles of the training target. The notebook applies those same cutoffs to the test set.

## Run in Google Colab

1. Open [SalesPridiction.ipynb in Colab](https://colab.research.google.com/drive/1ggt9coMxCSiA5Fqj35v4JVG1_XhtNxKv). You can also upload the notebook from this repository to Colab.
2. Run the first cell and upload your CSV with the exact filename `Superstore.csv`.
3. Keep `TARGET = 'Profit'` to predict profit, or change it to `TARGET = 'Sales'` to predict sales. The notebook uses Sales as an input only in Profit mode.
4. Run the remaining cells in order to generate the metrics, plots, and subcategory summary.

**Dependencies:** Python, pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.

**Required CSV columns:** `Order Date`, `Ship Mode`, `Segment`, `Region`, `Category`, `Sub-Category`, `Sales`, `Quantity`, `Discount`, and `Profit`. The notebook renames `Sub-Category` to `Sub Category` when it loads the CSV.

## Evaluation and outputs

| Task | Metrics and plots |
| --- | --- |
| Regression | Train and test MAE, MSE, and R², plus actual-versus-predicted plots |
| Classification | Train and test accuracy, test macro precision, recall, and F1, plus a test confusion matrix |
| Subcategory analysis | Sales, profit, quantity, and margin summary, plus a bar chart comparing total sales and profit |

The notebook generates the results when run. Its random split measures performance on held-out order rows. Evaluating forecasts for future orders would require a date-based split.
