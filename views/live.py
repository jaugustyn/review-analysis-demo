"""Live analysis: a pasted Ceneo link, the four methods on the reviews from the product's page.
Where it cannot run (no GPU or Ollama), the page shows the recorded analyses of a few products instead."""

from datetime import date

import streamlit as st

from src.app_data import live_unavailable_reason, load_live_examples
from src.ceneo import product_link
from src.config import LIVE_EXAMPLE_IDS, LLM_MODEL
from src.formatting import fmt_seconds, md_escape, shorten
from src.product_view import show_product

EXAMPLE_LINK = product_link(LIVE_EXAMPLE_IDS[0])

st.title("Analiza na żywo")

reason = live_unavailable_reason()
if reason:
    examples, reviews = load_live_examples()
    st.info(f"Analiza na żywo jest tu niedostępna: {reason}. Działa na komputerze z kartą graficzną NVIDIA "
            f"i Ollamą. Poniżej wyniki takiej analizy zapisane wcześniej dla {len(examples)} produktów.",
            icon=":material/info:")
    product_id = st.segmented_control("Zapisana analiza", list(examples), default=next(iter(examples)), required=True,
                                      format_func=lambda pid: shorten(examples[pid]["title"], 40))
    example = examples[product_id]
    st.caption(f"Analiza z {date.fromisoformat(example['date']):%d.%m.%Y} trwała {fmt_seconds(example['seconds'])}.")
    show_product(product_id, example, reviews[reviews["product_id"] == product_id], LLM_MODEL)
    st.stop()

with st.form("live"):
    link = st.text_input("Link do dowolnego produktu na Ceneo", placeholder=EXAMPLE_LINK)
    submitted = st.form_submit_button("Analizuj", type="primary")
st.caption(f"Analizujemy pierwszą stronę opinii, zwykle 10. Przykład: `{EXAMPLE_LINK}`")

if submitted and link:
    from src.live import LiveError, analyse_link

    bar = st.progress(0.0, "Pobieranie opinii z Ceneo...")
    try:
        st.session_state.live_result = analyse_link(
            link, lambda done, total: bar.progress(done / total, f"LLM: {done} z {total} opinii"))
    except LiveError as error:
        st.error(str(error))
    bar.empty()

result = st.session_state.get("live_result")
if result:
    st.markdown(f"**{md_escape(result['title'])}** · analiza zajęła {fmt_seconds(result['seconds'])}")
    show_product(result["product_id"], result, result["reviews"], LLM_MODEL)
