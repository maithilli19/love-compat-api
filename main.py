import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Love Compatibility API")
model = joblib.load("model.joblib")


class NamesInput(BaseModel):
    name_a: str
    name_b: str


def extract_features(name_a: str, name_b: str) -> tuple[list[float], float]:
    set_a = {c.lower() for c in name_a if c.isalpha()}
    set_b = {c.lower() for c in name_b if c.isalpha()}
    if not set_a or not set_b:
        return [0.0, 0.0], 0.0
    shared_ratio = len(set_a & set_b) / len(set_a | set_b)
    unique_total = float(len(set_a | set_b))
    return [shared_ratio, unique_total], shared_ratio


@app.get("/model-info")
def model_info():
    return {
        "model_type": type(model).__name__,
        "artifact": "model.joblib",
        "features": ["shared_letter_ratio", "unique_letter_count"],
    }


@app.post("/compatibility")
def check_compatibility(payload: NamesInput):
    features, shared_ratio = extract_features(payload.name_a, payload.name_b)
    raw_score = float(model.predict([features])[0])
    score = round(max(0.0, min(100.0, raw_score)), 2)
    return {
        "name_a": payload.name_a,
        "name_b": payload.name_b,
        "shared_letter_ratio": round(shared_ratio, 3),
        "compatibility_percent": score,
    }
