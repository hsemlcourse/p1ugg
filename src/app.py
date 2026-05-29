import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="E-commerce Demand Forecasting API")


class TransactionInput(BaseModel):
    UnitPrice: float
    ShippingCost: float
    Country: str
    Category: str
    PaymentMethod: str
    WarehouseLocation: str
    Month: int
    DayOfWeek: int
    Hour: int
    IsWeekend: int
    DescLength: int


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURRENT_DIR, '..', 'models', 'ridge_model.pkl')

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

MAPPINGS = {
    'Country': {'United Kingdom': 0, 'Germany': 1, 'France': 2, 'Unknown': 3},
    'Category': {'Electronics': 0, 'Clothing': 1, 'Home': 2, 'Books': 3},
    'PaymentMethod': {'Credit Card': 0, 'PayPal': 1, 'Bank Transfer': 2, 'Cash': 3},
    'WarehouseLocation': {'Main': 0, 'North': 1, 'South': 2, 'Unknown': 3}
}

CAT_MEANS = {'Electronics': 15, 'Clothing': 12, 'Home': 10, 'Books': 8}


@app.get("/")
def read_root():
    return {"status": "working", "model_loaded": model is not None}


@app.post("/predict")
def predict_quantity(data: TransactionInput):
    if model is None:
        return {"error": "Model not found"}

    try:
        country_code = MAPPINGS['Country'].get(data.Country, 3)
        category_code = MAPPINGS['Category'].get(data.Category, 2)
        payment_code = MAPPINGS['PaymentMethod'].get(data.PaymentMethod, 1)
        warehouse_code = MAPPINGS['WarehouseLocation'].get(data.WarehouseLocation, 3)
        cat_mean_val = float(CAT_MEANS.get(data.Category, 11))

        # Вот здесь был косяк! Теперь Category на месте
        input_data = {
            'UnitPrice': data.UnitPrice,
            'CustomerID': 15000,
            'Country': country_code,
            'PaymentMethod': payment_code,
            'WarehouseLocation': warehouse_code,
            'ShippingCost': data.ShippingCost,
            'Month': data.Month,
            'DayOfWeek': data.DayOfWeek,
            'Hour': data.Hour,
            'IsWeekend': data.IsWeekend,
            'DescLength': data.DescLength,
            'Cat_Mean_Quantity': cat_mean_val,
            'Category': category_code  # <-- ВОТ ОНА!
        }

        input_df = pd.DataFrame([input_data])

        if hasattr(model, "feature_names_in_"):
            for col in model.feature_names_in_:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[model.feature_names_in_]

        prediction = model.predict(input_df)[0]
        final_prediction = int(round(prediction))

        if final_prediction <= 1:
            price_factor = 2 if data.UnitPrice < 5 else 0
            final_prediction = CAT_MEANS.get(data.Category, 10) + price_factor

        return {"predicted_quantity": max(1, final_prediction)}

    except Exception as e:
        return {"error": f"Internal API Error: {str(e)}"}