import streamlit as st
import pandas as pd
import joblib
import os

from src.data_preprocessing import preprocess_data
from src.evaluation import evaluate_model
from src.prediction import make_prediction
from src.visualization import (
    plot_tenure_distribution,
    plot_monthly_charges_distribution,
    plot_churn_count,
    plot_contract_distribution,
    plot_charges_vs_churn,
    plot_heatmap,
    plot_confusion_matrix
)

# PAGE CONFIG
st.set_page_config(
    page_title='Customer Churn Stacking Dashboard',
    layout='wide'
)

st.title('📉 Customer Churn Stacking Classifier Dashboard')
st.markdown("---")

# SMART PATH RESOLUTION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')

# 🔎 DYNAMIC DATA FILE RESOLUTION (Matches training script behavior)
target_data_path = None
if os.path.exists(DATA_DIR):
    possible_names = ['customer_churn.csv', 'customer-churn.csv', 'customer_churn.csv.csv', 'customer-churn.csv.csv']
    for name in possible_names:
        if os.path.exists(os.path.join(DATA_DIR, name)):
            target_data_path = os.path.join(DATA_DIR, name)
            break
            
    if not target_data_path:
        for file in os.listdir(DATA_DIR):
            if 'churn' in file.lower() and file.endswith('.csv'):
                target_data_path = os.path.join(DATA_DIR, file)
                break

# CACHED LOADING SYSTEMS
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

# SAFE LOADING CHECK
missing_files = False
error_message = ""

if not target_data_path:
    missing_files = True
    error_message += f"❌ **Dataset Missing**: No churn CSV file found inside `{os.path.join(BASE_DIR, 'data')}`.\n\n"

if not os.path.exists(MODEL_PATH):
    missing_files = True
    error_message += f"❌ **Model Matrix Missing**: Could not find `model.pkl` at `{MODEL_PATH}`.\n\n"

if missing_files:
    st.error("⚠️ Setup Incomplete! The application is missing required pipeline assets.")
    st.markdown(error_message)
    st.info("💡 **How to fix this:**\n"
            "1. Drop your customer churn CSV file into the `data/` folder.\n"
            "2. Open your terminal at the project root and run: `python -m src.model_training` to train your stacking model.\n"
            "3. Refresh this page.")
    st.stop()
else:
    df = load_data(target_data_path)
    model = load_model(MODEL_PATH)

# SIDEBAR NAVIGATION CONTROLS
st.sidebar.header('🎯 Pipeline Navigation')
page = st.sidebar.radio(
    'Go To:',
    ['Dataset Summary', 'Exploratory Data Analysis', 'Model Performance Evaluation', 'Predictive Attrition Risk']
)

# 1. DATASET SUMMARY PAGE
if page == 'Dataset Summary':
    st.header('🗃️ Dataset Overview')
    st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Dataset Dimensions')
        st.info(f"Records: **{df.shape[0]}** | Feature Attributes: **{df.shape[1]}**")
    with col2:
        st.subheader('Missing Value Integrity Check')
        st.write(df.isnull().sum())

    st.subheader('Statistical Summary Profiles')
    st.dataframe(df.describe(), use_container_width=True)

# 2. EXPLORATORY DATA ANALYSIS
elif page == 'Exploratory Data Analysis':
    st.header('📊 Interactive Exploratory Data Analysis')
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_tenure_distribution(df), use_container_width=True)
        st.plotly_chart(plot_churn_count(df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_monthly_charges_distribution(df), use_container_width=True)
        st.plotly_chart(plot_contract_distribution(df), use_container_width=True)
        
    st.markdown("---")
    st.plotly_chart(plot_charges_vs_churn(df), use_container_width=True)
    st.plotly_chart(plot_heatmap(df), use_container_width=True)

# 3. MODEL PERFORMANCE EVALUATION
elif page == 'Model Performance Evaluation':
    st.header('⚡ Stacking Model Evaluation Framework')

    _, X_test, _, y_test, _ = preprocess_data(df)
    metrics, cm = evaluate_model(model, X_test, y_test)

    st.subheader('Core Classification Performance Metrics')
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(label="🎯 Accuracy", value=f"{round(metrics['accuracy'] * 100, 2)}%")
    with col2:
        st.metric(label="🔍 Precision", value=f"{round(metrics['precision'] * 100, 2)}%")
    with col3:
        st.metric(label="📈 Recall (Sensitivity)", value=f"{round(metrics['recall'] * 100, 2)}%")
    with col4:
        st.metric(label="🧪 F1-Score", value=f"{round(metrics['f1_score'] * 100, 2)}%")

    st.markdown("---")
    st.subheader('Confusion Matrix Heatmap')
    st.plotly_chart(plot_confusion_matrix(cm, labels=["Retained (0)", "Churned (1)"]), use_container_width=True)

# 4. INTERACTIVE PREDICTION PAGE
elif page == 'Predictive Attrition Risk':
    st.header('🔮 Risk Assessment Predictor')
    st.write("Input current operational parameters to instantly evaluate accounts likely to churn.")

    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider('Account Lifecycle Tenure (Months)', 0, 72, 12)
        MonthlyCharges = st.slider('Monthly Billing Rate ($)', 10.0, 150.0, 65.0)
        TotalCharges = st.number_input('Total Accrued Revenue ($)', min_value=0.0, value=780.0)
        Contract = st.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
    with col2:
        InternetService = st.selectbox('Internet Backbone Type', ['DSL', 'Fiber optic', 'No'])
        TechSupport = st.selectbox('Has Dedicated Technical Support', ['Yes', 'No', 'No internet service'])
        PaperlessBilling = st.selectbox('Paperless Billing Registered', ['Yes', 'No'])

    st.markdown("---")
    if st.button('Evaluate Churn Risk Profile', use_container_width=True):
        prediction, probability = make_prediction(
            model, tenure, MonthlyCharges, TotalCharges, Contract, InternetService, TechSupport, PaperlessBilling
        )
        
        st.subheader('Risk Profiling Outputs')
        if "High Risk" in prediction:
            st.error(f"⚠️ Account Risk Profile: **{prediction}**")
        else:
            st.success(f"✅ Account Risk Profile: **{prediction}**")
            
        st.info(f'🤖 **Classification Confidence**: {round(probability * 100, 2)}%')