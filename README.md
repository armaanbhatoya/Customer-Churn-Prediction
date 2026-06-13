#  Customer Churn Prediction

A Machine Learning web application that predicts whether a telecom customer is likely to churn, built with Python, scikit-learn, and Streamlit.

**Live Demo:** [Click here to view the app](https://customer-churn-prediction-ml-xyz.streamlit.app/)

---

##  Project Overview

Customer churn is one of the biggest challenges in the telecom industry. This project builds a classification model to predict churn based on customer demographics, account information, and service usage — helping businesses take proactive retention actions.

---

##  Dataset

- **Source:** [Telecom Customer Churn Insights — Kaggle](https://www.kaggle.com/datasets/abdullah0a/telecom-customer-churn-insights-for-analysis)
- **Records:** ~1000 customers
- **Features:** Age, Gender, Tenure, Monthly Charges, Total Charges, Contract Type, Internet Service, Tech Support
- **Target:** Churn (Yes / No)

---

## Tech Stack

|    Tool                      |    Purpose                         |
|      ---                     |        ---                         |
|    Python                    |    Core programming language       |
|    Pandas & NumPy            |    Data manipulation               |
|    Matplotlib & Seaborn      |    Data visualization              |
|    Scikit-learn              |    ML model training & evaluation  |
|    Streamlit                 |    Web app deployment              |
|    Pickle                    |    Model serialization             |

---

## Models Trained

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

---

## Project Structure

Customer_Churn_Prediction/

|-- app.py                      # Streamlit web application

|-- notebook.ipynb              # EDA, preprocessing, model training

|-- customer_churn_data.csv     # Dataset

|-- model.pkl                   # Trained ML model 

|-- scaler.pkl                  # Feature scaler

|-- feature_cols.pkl            # Feature column names

|-- requirements.txt            # Python dependencies


---

##  App Features

- Input customer details via interactive form
- Real-time churn probability with visual progress bar
- Personalized retention recommendations for at-risk customers
- Clean and intuitive UI

---

##  App Screenshot


![App Screenshot](screenshot.png)

---

## Author

**Armaan Bhatoya**
- GitHub: [@armaanbhatoya](https://github.com/armaanbhatoya)
- LinkedIn: [https://github.com/armaanbhatoya](https://www.linkedin.com/in/armaan-bhatoya-6516a5343/)

---