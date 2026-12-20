import joblib
import numpy as np
from sklearn.linear_model import LinearRegression


def name_features(name_a: str, name_b: str) -> list[float]:
    set_a = {c.lower() for c in name_a if c.isalpha()}
    set_b = {c.lower() for c in name_b if c.isalpha()}
    if not set_a or not set_b:
        return [0.0, 0.0]
    shared_ratio = len(set_a & set_b) / len(set_a | set_b)  # 0 = all different, 1 = identical set
    unique_total = float(len(set_a | set_b))
    return [shared_ratio, unique_total]


# Generate training pairs: lower shared_ratio -> closer to 100%
rng = np.random.default_rng(42)
X = []
y = []
for _ in range(500):
    shared_ratio = float(rng.uniform(0.0, 1.0))
    unique_total = float(rng.integers(2, 16))
    score = max(0.0, min(100.0, 100.0 * (1.0 - shared_ratio)))
    X.append([shared_ratio, unique_total])
    y.append(score)

model = LinearRegression()
model.fit(np.array(X), np.array(y))

joblib.dump(model, "model.joblib")
print("Saved model.joblib. Sample (no overlap):", model.predict([name_features("Rohan", "Maya")])[0])
print("Sample (same letters):", model.predict([name_features("Listen", "Silent")])[0])
