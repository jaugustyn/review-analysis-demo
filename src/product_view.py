"""One product on screen: key numbers, the report for the manager and topics with quotes.
Shared by the Produkt page and the live analysis."""

import altair as alt
import pandas as pd
import streamlit as st

from src.app_data import LABEL_SIZE, SECTION_SPACE, readable
from src.ceneo import product_link
from src.formatting import INK, NEGATIVE, POSITIVE, SOURCE_LABELS, fmt_int, fmt_num, md_escape, shorten
from src.topics import TOPIC_LABELS, topic_summary


def show_product(product_id: str, product: dict, reviews: pd.DataFrame, llm_model: str) -> None:
    """product: ceneo_rating, ceneo_reviews and report (from products.json or the live analysis).
    The product's name is shown by the caller."""
    report = product["report"]
    # One line instead of tiles, so the whole report fits on the first screen. Counts rather than percentages,
    # as there are only about 10 reviews.
    st.markdown(
        f"**{len(reviews)} z {fmt_int(product['ceneo_reviews'])}** opinii z pierwszej strony "
        f"[Ceneo]({product_link(product_id)}) · średnia **{fmt_num(reviews['rating'].mean(), 1)}\u00a0★** "
        f"(wszystkie opinie: {fmt_num(product['ceneo_rating'], 1)}\u00a0★) · negatywne: "
        f"**{(reviews['sentiment'] == 'negative').sum()} z {len(reviews)}**")

    st.space(SECTION_SPACE)
    st.subheader("Raport dla menedżera")
    st.markdown(md_escape(report["summary"]))
    for column, heading, items, empty in zip(
        st.columns(2, gap="large"), ["Co klienci chwalą", "Co poprawić"], [report["strengths"], report["improvements"]],
        ["Nikt niczego nie chwali w tych opiniach.", "Nikt niczego nie krytykuje w tych opiniach."],
    ):
        column.markdown(f"**{heading}**\n" + "\n".join(f"- {md_escape(item)}" for item in items))
        if not items:
            column.markdown(empty)
    st.caption(f"Raport napisał LLM ({llm_model}) na podstawie tematów i cytatów z opinii.")

    st.space(SECTION_SPACE)
    st.subheader("Tematy")
    sources = ["llm", "keywords"]
    source = st.segmented_control("Źródło tematów", sources, default="llm", required=True,
                                  format_func=SOURCE_LABELS.get, key="topic_source")
    summary = topic_summary(reviews, source)
    chart_data = pd.DataFrame({
        "Temat": summary["topic"].map(TOPIC_LABELS),
        "Kierunek": summary["polarity"].map({"positive": "Chwalą", "negative": "Narzekają"}),
        "Opinie": summary["reviews"],
        "Wartość": summary["reviews"].where(summary["polarity"] == "positive", -summary["reviews"]),
    })
    # The same scale on both sides, with room for the numbers next to the longest bar
    limit = max(chart_data["Opinie"].max(), 1) * 1.15
    bars = alt.Chart(chart_data).mark_bar(size=22, cornerRadius=3).encode(
        x=alt.X("Wartość:Q", title="Liczba opinii (narzekają ← → chwalą)", scale=alt.Scale(domain=[-limit, limit]),
                axis=alt.Axis(labelExpr="abs(datum.value)", tickMinStep=1)),
        y=alt.Y("Temat:N", sort=list(TOPIC_LABELS.values()), title=None, axis=alt.Axis(labelLimit=200)),
        color=alt.Color("Kierunek:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Chwalą", "Narzekają"], range=[POSITIVE, NEGATIVE])),
        tooltip=["Temat:N", "Kierunek:N", "Opinie:Q"],
    )
    right = bars.transform_filter("datum.Wartość > 0").mark_text(align="left", dx=4, fontSize=LABEL_SIZE).encode(
        text="Opinie:Q", color=alt.value(INK))
    left = bars.transform_filter("datum.Wartość < 0").mark_text(align="right", dx=-4, fontSize=LABEL_SIZE).encode(
        text="Opinie:Q", color=alt.value(INK))
    st.altair_chart(readable((bars + right + left).properties(height=300)), width="stretch")
    # Totals of both sources, so the difference can be read without adding up bars; the shown one in bold.
    totals = {s: (summary if s == source else topic_summary(reviews, s))["reviews"].sum() for s in sources}
    st.markdown("Wzmianki o tematach: " + " · ".join(
        f"**{SOURCE_LABELS[s]} {totals[s]}**" if s == source else f"{SOURCE_LABELS[s]} {totals[s]}" for s in sources))

    for topic, label in TOPIC_LABELS.items():
        rows = summary[summary["topic"] == topic].set_index("polarity")
        praise, complaints = rows.loc["positive"], rows.loc["negative"]
        if not praise["reviews"] and not complaints["reviews"]:
            continue
        with st.expander(f"{label}: chwalą {praise['reviews']}, narzekają {complaints['reviews']}"):
            for column, heading, row in zip(st.columns(2, gap="large"), ["Chwalą", "Narzekają"], [praise, complaints]):
                column.markdown(f"**{heading}**")
                for quote in row["quotes"][:3]:
                    column.markdown(f"> {md_escape(shorten(quote, 300))}")
                if not row["quotes"]:
                    column.caption("Brak opinii.")
