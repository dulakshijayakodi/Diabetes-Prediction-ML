# Predictive Analysis and Early Detection of Diabetes using Machine Learning

This repository contains the final year project focused on developing an end-to-end machine learning pipeline to predict the early risk of developing diabetes mellitus by integrating multi-source healthcare datasets.

## Project Overview
Traditional diabetes prediction models often rely on single-source datasets specific to isolated demographics, leading to population bias. To overcome this, this project implements a robust data engineering pipeline that merges heterogeneous datasets containing over 100,000 records of clinical diagnostic markers and lifestyle factors.

## Key Pipeline Steps
1. Data Ingestion & Integration:Combined multiple healthcare datasets into a unified dataframe (109,054 rows, 14 columns).
2. Preprocessing: Handled missing values using median imputation for numerical features and categorized missing textual data as 'Unknown'.
3. Encoding & Scaling: Applied Label Encoding for categorical variables (`gender`, `smoking_history`) and standardized numerical features using `StandardScaler`.
4. Model Training & Evaluation:Evaluated multiple supervised classification algorithms including Logistic Regression, Support Vector Machine (SVM), Random Forest, and XGBoost.

## Performance Summary
Across the evaluated models, tree-based ensemble classifiers demonstrated superior capability in handling non-linear interactions within the multi-source data:
- XGBoost: Highest accuracy of **97.44% (Macro F1: 0.92)
- Random Forest:** Optimal predictive performance with 97.29% accuracy (Macro F1: 0.92, Weighted F1: 0.97)
- SVM:** 96.30% accuracy
- Logistic Regression:** 94.41% accuracy

## Tech Stack
- Language: Python
- Environment: Google Colab
- Libraries: Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn

## How to Run
1. Open the repository.
2. Upload the .ipynb file to Google Colab.
3. Upload the CSV files (diabetes.csv and diabetes_prediction_dataset.csv) to the same environment.
4. Run all code cells.

## Future Work
- Deploying the predictive pipeline using lightweight web frameworks such as Streamlit
- Incorporating a wider range of clinical features to further enhance model generalizability.
