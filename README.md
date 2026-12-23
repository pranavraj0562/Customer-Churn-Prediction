# Customer Churn Prediction

## Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecommunications customer is likely to leave a service provider.

The project uses customer demographic information, service subscriptions, contract details, payment methods and billing information to identify potential customer churn.

## Objectives

- Analyse customer behaviour and identify churn patterns.
- Perform data cleaning and preprocessing.
- Build and evaluate classification models.
- Optimize model performance.
- Develop a reusable customer churn prediction system.

## Dataset

**Source:** IBM Telco Customer Churn Dataset

- Total records: 7,043
- Features: 19 input features
- Target variable: Churn
- Churned customers: 1,869
- Non-churned customers: 5,174

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook
- Custom Gradient Boosting implementation

## Project Workflow

1. Environment Setup
2. Dataset Acquisition
3. Exploratory Data Analysis
4. Data Preprocessing
5. Baseline Model Development
6. Model Optimization
7. Final Model Evaluation
8. Model Deployment and Project Finalization

## Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 76.65% |
| Precision | 54.24% |
| Recall | 77.01% |
| F1-Score | 63.65% |
| Specificity | 76.52% |
| ROC-AUC | 84.59% |

The final custom Gradient Boosting model uses 200 estimators, a learning rate of 0.1, maximum tree depth of 3 and a classification threshold of 0.3.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── dataset/
├── models/
│   ├── customer_churn_model.pkl
│   └── customer_churn_final.pkl
├── notebooks/
├── outputs/
├── src/
│   ├── __init__.py
│   ├── custom_gradient_boosting.py
│   └── predict.py
├── customer_churn_analysis.ipynb
├── requirements.txt
└── README.md
```

## Running the Project

Activate the virtual environment:

```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

Run the prediction application:

```bash
python src/predict.py
```

The application returns a churn prediction, estimated churn probability and risk category.

## Model Implementation Note

Due to an environment restriction affecting Scikit-learn imports, the final reusable model was implemented using NumPy and a custom regression-tree-based Gradient Boosting approach.

This implementation is inspired by Gradient Boosting but is not identical to Scikit-learn's GradientBoostingClassifier.

The classification threshold of 0.3 was carried over from earlier validation experiments and was not independently optimized for the custom implementation.

## Future Improvements

- Develop a web-based prediction interface.
- Improve precision while maintaining strong churn recall.
- Perform further threshold optimization.
- Add customer-level explanations using feature contribution techniques.
- Deploy the model as a REST API.

## Author

Machine Learning Project — Customer Churn Prediction
