import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

with open(Path(__file__).with_name("model.pickle"), "rb") as file:
    artifacts = pickle.load(file)

model = artifacts["model"]
encoder = artifacts["encoder"]
cat_cols = artifacts["cat_cols"]
categories = dict(zip(cat_cols, encoder.categories_))

st.title("Сколько стоит машина")

with st.form("car"):
    year = st.number_input("Год выпуска", value=2014)
    km_driven = st.number_input("Пробег, км", value=70000)
    mileage = st.number_input("Экономичность, км на единицу топлива", value=19.37)
    engine = st.number_input("Объём двигателя, см³", value=1248)
    max_power = st.number_input("Мощность, bhp", value=81.86)
    fuel = st.selectbox("Топливо", categories["fuel"])
    seller_type = st.selectbox("Тип продавца", categories["seller_type"])
    transmission = st.selectbox("Коробка передач", categories["transmission"])
    owner = st.selectbox("Владелец", categories["owner"])
    seats = st.selectbox("Количество мест", categories["seats"], index=2)
    submitted = st.form_submit_button("Предсказать")

if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "seats": seats,
    }])

    # кодируем категории так же, как в ноутбуке, скейлер уже внутри model
    encoded = encoder.transform(car[cat_cols])
    X = pd.concat([car.drop(columns=cat_cols), encoded], axis=1)
    prediction = model.predict(X[artifacts["feature_columns"]])[0]
    st.write(f"Прогноз цены: {prediction:.0f}")
