"""One demo product: what customers praise and criticise, by topic, with quotes and a report for the manager."""

import streamlit as st

from src.app_data import load_demo, load_metrics, load_products
from src.formatting import shorten
from src.product_view import show_product

products = load_products()
demo = load_demo()

st.title("Produkt")

labels = {pid: shorten(p["title"], 90) for pid, p in products.items()}
product_id = st.selectbox("Produkt", list(labels), format_func=labels.get, label_visibility="collapsed")
show_product(product_id, products[product_id], demo[demo["product_id"] == product_id], load_metrics()["llm_model"])
