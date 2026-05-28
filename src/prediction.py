import pandas as pd

def make_prediction(model, tenure, MonthlyCharges, TotalCharges, Contract, InternetService, TechSupport, PaperlessBilling):
    # Pack parameters exactly matching schema expected by preprocessor pipeline
    input_data = pd.DataFrame([{
        'tenure': tenure,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges,
        'Contract': Contract,
        'InternetService': InternetService,
        'TechSupport': TechSupport,
        'PaperlessBilling': PaperlessBilling
    }])
    
    # Compute operational predictions
    prediction_code = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    
    prediction_label = "High Risk of Churning" if prediction_code == 1 else "Loyal (Likely to Stay)"
    confidence = probabilities[prediction_code]
    
    return prediction_label, confidence