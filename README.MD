
# Customer Segmentation Using K-Means

## About Project
This project uses K-Means Clustering to group mall customers based on their Annual Income and Spending Score.

A Streamlit application is developed to predict the customer segment.

## Technologies Used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- K-Means Clustering
- KneeLocator
- Pickle
- Streamlit

## Dataset
Mall Customers Dataset

Features used:
- Annual Income (k$)
- Spending Score (1-100)

## Project Workflow
1. Data Loading
2. Data Cleaning
3. Data Visualization
4. Feature Selection
5. Data Standardization
6. Elbow Method
7. Optimal K Selection
8. K-Means Model Training
9. Customer Segmentation
10. Model Evaluation
11. Model Saving using Pickle
12. Streamlit Application

## Application Features
- Customer Income Input
- Spending Score Input
- Customer Cluster Prediction
- Customer Cluster Visualization
- Cluster Analysis

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Files
- `experiments.ipynb` - Model training and analysis
- `app.py` - Streamlit application
- `model.pkl` - Trained K-Means model
- `scaler.pkl` - StandardScaler
- `data/` - Dataset files
- `requirements.txt` - Required libraries

