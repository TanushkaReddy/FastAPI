from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load models
log_model = joblib.load("logistic.pkl")
knn_model = joblib.load("knn.pkl")
svm_model = joblib.load("svm.pkl")

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "Iris ML API Running"}

@app.post("/predict/{model_name}")
def predict(model_name: str, data: IrisInput):

    df = pd.DataFrame([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])

    # Select model
    if model_name == "logistic":
        model = log_model
    elif model_name == "knn":
        model = knn_model
    elif model_name == "svm":
        model = svm_model
    else:
        return {"error": "Invalid model name"}

    prediction = model.predict(df)[0]

    species = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    return {
        "model_used": model_name,
        "prediction": int(prediction),
        "species": species[prediction]
    }