"""Analiza opinii – Streamlit entry point: page navigation.

Run: uv run streamlit run app.py --server.port 8502
"""

import streamlit as st

from src.config import METRICS_PATH, ROOT

st.set_page_config(page_title="Analiza opinii", page_icon=":material/reviews:", layout="wide")
# The icon alone is shown when the sidebar is collapsed.
st.logo(str(ROOT / "assets" / "logo.svg"), size="large", icon_image=str(ROOT / "assets" / "logo_icon.svg"))

if not METRICS_PATH.exists():
    st.error("Brak policzonych wyników. Najpierw uruchom: `uv run python prepare_data.py` i `uv run python analyze.py`")
    st.stop()

page = st.navigation([
    st.Page("views/product.py", title="Produkt", icon=":material/inventory_2:", default=True),
    st.Page("views/live.py", title="Analiza na żywo", icon=":material/bolt:"),
    st.Page("views/comparison.py", title="Porównanie metod", icon=":material/compare_arrows:"),
    st.Page("views/reviews.py", title="Opinie", icon=":material/chat:"),
])
page.run()
