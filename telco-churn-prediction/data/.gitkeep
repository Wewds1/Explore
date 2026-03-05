# File path: d:\Engine\main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

# 1. Initialize App
app = FastAPI(title="Customer Churn Prediction API")

# 2. Load Models (Run once when the server starts)
model = joblib.load("models/model.joblib")
preprocessor = joblib.load("models/preprocessor.joblib")

# 3. Define the Input Data Schema using Pydantic
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# 4. Create the Prediction Endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        # Convert JSON payload to DataFrame
        df = pd.DataFrame([customer.model_dump()])
        
        # Apply preprocessing
        processed_data = preprocessor.transform(df)
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0][1]
        
        return {
            "churn_prediction": int(prediction),
            "churn_probability": float(probability)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))