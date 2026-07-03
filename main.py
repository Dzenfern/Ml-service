from fastapi import FastAPI
from pydantic import BaseModel
import joblib as jb

app = FastAPI()

model = jb.load("./model/model.pkl")
vectorizer = jb.load("./vectorizer/vectorizer.pkl")

class LogRequest(BaseModel):
    message: str


@app.post("/classify")
def classify_log(request: LogRequest):

    transformed = vectorizer.transform([request.message])

    prediction = model.predict(transformed)[0]

    probabilities = model.predict_proba(transformed)[0]

    confidence = float(max(probabilities))

    return {
        "category": prediction,
        "confidence": confidence
        }