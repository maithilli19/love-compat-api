# Love Compatibility API (FastAPI + scikit-learn)

A FastAPI service that checks letter-overlap compatibility between two names using a `LinearRegression` model saved with `joblib`.

## Run Locally

```bash
pip install -r requirements.txt
py train.py
py -m fastapi dev main.py
