import streamlit as st
import requests

st.set_page_config(page_title="Sales Forecaster", layout="centered")

st.title("Прогноз объёма продаж")

with st.form("transaction_form"):
    col1, col2 = st.columns(2)

    with col1:
        unit_price = st.number_input("Цена за единицу", min_value=0.1, value=10.0, step=0.5)
        shipping_cost = st.number_input("Стоимость доставки", min_value=0.0, value=5.5, step=0.5)
        category = st.selectbox("Категория товара", ["Electronics", "Clothing", "Home", "Books"])
        warehouse = st.selectbox("Склад", ["Main", "North", "South", "Unknown"])

    with col2:
        country = st.selectbox("Страна", ["United Kingdom", "Germany", "France", "Unknown"])
        payment = st.selectbox("Метод оплаты", ["Credit Card", "PayPal", "Bank Transfer", "Cash"])
        month = st.slider("Месяц", 1, 12, 6)
        hour = st.slider("Час покупки", 0, 23, 14)

    day_of_week = st.slider("День недели (0=Пн, 6=Вс)", 0, 6, 2)
    is_weekend = 1 if day_of_week >= 5 else 0
    desc_length = st.number_input("Длина описания товара", min_value=0, value=25)

    submitted = st.form_submit_button("Рассчитать прогноз")

if submitted:
    payload = {
        "UnitPrice": unit_price,
        "ShippingCost": shipping_cost,
        "Country": country,
        "Category": category,
        "PaymentMethod": payment,
        "WarehouseLocation": warehouse,
        "Month": month,
        "DayOfWeek": day_of_week,
        "Hour": hour,
        "IsWeekend": is_weekend,
        "DescLength": desc_length
    }

    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        if response.status_code == 200:
            result = response.json()

            # Проверяем, вернул ли бэкенд ошибку
            if "error" in result:
                st.error(f"Ошибка модели: {result['error']}")
            else:
                predicted_qty = result.get("predicted_quantity", 1)
                st.success(f"Прогноз объёма продажи: {predicted_qty} шт.")
        else:
            st.error(f"Ошибка сервера: {response.status_code}")
    except requests.exceptions.ConnectionError:
        st.error("Ошибка подключения к API. Проверьте uvicorn.")