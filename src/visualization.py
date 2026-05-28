import plotly.express as px
import plotly.figure_factory as ff
import pandas as pd

def plot_tenure_distribution(df):
    return px.histogram(df, x='tenure', nbins=30, title='Customer Tenure Distribution (Months)', color_discrete_sequence=['#636EFA'])

def plot_monthly_charges_distribution(df):
    return px.box(df, y='MonthlyCharges', title='Monthly Charges Distribution', color_discrete_sequence=['#EF553B'])

def plot_churn_count(df):
    return px.histogram(df, x='Churn', title='Churn Count (Target Class Balance)', color='Churn')

def plot_contract_distribution(df):
    return px.pie(df, names='Contract', title='Contract Type Distribution', hole=0.3)

def plot_charges_vs_churn(df):
    if 'TotalCharges' in df.columns:
        # Convert temporarily to clean plotting visuals if object type strings linger
        temp_df = df.copy()
        temp_df['TotalCharges'] = pd.to_numeric(temp_df['TotalCharges'], errors='coerce')
        return px.box(temp_df, x='Churn', y='TotalCharges', title='Total Charges vs Churn Status', color='Churn')
    return px.box(df, x='Churn', y='MonthlyCharges', title='Monthly Charges vs Churn Status', color='Churn')

def plot_heatmap(df):
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    corr = numeric_df.corr()
    fig = px.imshow(
        corr, 
        text_auto=".2f", 
        title="Correlation Heatmap Matrix",
        color_continuous_scale='RdBu_r'
    )
    return fig

def plot_confusion_matrix(cm, labels):
    fig = ff.create_annotated_heatmap(
        z=cm, 
        x=labels, 
        y=labels, 
        colorscale='Reds',
        showscale=True
    )
    fig.update_layout(title="Interactive Confusion Matrix", xaxis_title="Predicted Class Label", yaxis_title="Actual Class Label")
    return fig