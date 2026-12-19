"""Comparison of the four methods: quality, time and what the LLM would cost through an API."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.app_data import LABEL_SIZE, load_eval, load_metrics, readable
from src.config import API_PRICES_CHECKED
from src.formatting import (
    GRAY, INK, METHOD_LABELS, NEGATIVE, NEUTRAL, POSITIVE, SENTIMENT_LABELS, SOURCE_LABELS, TEAL, fmt_int, fmt_num,
    fmt_pct, fmt_pln, fmt_seconds,
)
from src.llm import api_costs
from src.topics import TOPIC_LABELS, manual_check

HIGHLIGHT = "background-color: #E1F0EC"
HIGHLIGHTED = ["tfidf", "llm"]  # the two methods the conclusion is about

metrics = load_metrics()
evaluated = load_eval()
methods = metrics["methods"]
n = metrics["eval_reviews"]
positive = metrics["class_shares"].get("positive", 0)
costs = api_costs(metrics["llm_tokens_per_1000"])
api_cost = f"{fmt_num(min(c['pln'] for c in costs))}–{fmt_pln(max(c['pln'] for c in costs))}"

st.title("Porównanie metod")
st.caption(f"Te same {fmt_int(n)} polskich opinii ze zbioru Allegro Reviews dla każdej metody; "
           "prawdą jest ocena klienta.")
# A fixed conclusion: the numbers under it are read from the results.
st.subheader("Do oceny wydźwięku wystarczy :primary[klasyczne ML], a :primary[LLM] opłaca się do tematów i skarg.",
             anchor=False)

table = pd.DataFrame({
    "Metoda": [METHOD_LABELS[m] for m in methods],
    "Trafność": [fmt_pct(v["accuracy"], 1) for v in methods.values()],
    "Czas na 1000 opinii": [fmt_seconds(v["seconds_per_1000"]) for v in methods.values()],
    "Koszt przez API na 1000 opinii": [api_cost if m == "llm" else "–" for m in methods],
})
highlight = [m in HIGHLIGHTED for m in methods]
right_aligned = st.column_config.TextColumn(alignment="right")
st.dataframe(table.style.apply(lambda row: [HIGHLIGHT if highlight[row.name] else ""] * len(row), axis=1),
             hide_index=True, width="content", column_config={column: right_aligned for column in table.columns[1:]})

check = manual_check()
topics = (f"**Tematy:** LLM poprawnie w {fmt_pct(check['llm'])} opinii, słowa kluczowe w {fmt_pct(check['keywords'])} "
          f"(ręczna ocena {check['reviews']} opinii). " if check else "")
st.markdown(f"{topics}**Opinie negatywne:** F1\u00a0{fmt_num(methods['llm']['f1']['negative'])} dla LLM, "
            f"{fmt_num(methods['tfidf']['f1']['negative'])} dla klasycznego ML.")

with st.expander("Szczegóły"):
    st.markdown(f"**Miary.** Trafność to odsetek opinii, w których werdykt zgadza się z oceną klienta. Bywa myląca: "
                f"metoda, która zawsze mówi „pozytywna”, ma {fmt_pct(positive)} trafności. Dlatego liczymy też F1 makro "
                f"(średnia F1 z trzech klas, 1 = bez błędów) – dla takiej metody wynosi tylko "
                f"{fmt_num(2 * positive / (1 + positive) / 3)}. F1 makro: "
                + " · ".join(f"{METHOD_LABELS[m]} {fmt_num(v['f1_macro'])}" for m, v in methods.items()) + ".")

    st.markdown("**Które opinie sprawiają kłopot**")
    per_class = pd.DataFrame([
        {"Metoda": METHOD_LABELS[m], "Klasa": SENTIMENT_LABELS[c], "F1": v["f1"][c]}
        for m, v in methods.items() for c in SENTIMENT_LABELS
    ])
    per_class["Etykieta"] = per_class["F1"].map(fmt_num)
    classes = list(SENTIMENT_LABELS.values())
    chart = alt.Chart(per_class).mark_bar(height=12, cornerRadius=3).encode(
        x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 (1 = bez błędów)",
                axis=alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1],
                              labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
        y=alt.Y("Metoda:N", sort=[METHOD_LABELS[m] for m in methods], title=None, axis=alt.Axis(labelLimit=240)),
        yOffset=alt.YOffset("Klasa:N", sort=classes),
        color=alt.Color("Klasa:N", sort=classes, title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=classes, range=[NEGATIVE, NEUTRAL, POSITIVE])),
        tooltip=["Metoda:N", "Klasa:N", alt.Tooltip("F1:Q", format=".2f")],
    )
    labels = chart.mark_text(align="left", dx=4, fontSize=LABEL_SIZE).encode(text="Etykieta:N", color=alt.value(INK))
    st.altair_chart(readable((chart + labels).properties(height=400)), width="stretch")
    st.caption("Najtrudniejsze są opinie neutralne (3★): klient pisze o zaletach i wadach naraz.")

    st.markdown("**Wzmianki o tematach**")
    counts = pd.DataFrame([
        {"Temat": TOPIC_LABELS[item["topic"]], "Źródło": SOURCE_LABELS[source]}
        for source in SOURCE_LABELS for raw in evaluated[f"topics_{source}"] for item in json.loads(raw)
    ]).value_counts().rename("Wzmianki").reset_index()
    sources = list(SOURCE_LABELS.values())
    chart = alt.Chart(counts).mark_bar(height=14, cornerRadius=3).encode(
        x=alt.X("Wzmianki:Q", title=f"Wzmianki o temacie w {fmt_int(n)} opiniach", axis=alt.Axis(format="d")),
        y=alt.Y("Temat:N", sort=list(TOPIC_LABELS.values()), title=None, axis=alt.Axis(labelLimit=200)),
        yOffset=alt.YOffset("Źródło:N", sort=sources),
        color=alt.Color("Źródło:N", sort=sources, title=None, legend=alt.Legend(orient="top", labelLimit=0),
                        scale=alt.Scale(domain=sources, range=[GRAY, TEAL])),
        tooltip=["Temat:N", "Źródło:N", "Wzmianki:Q"],
    )
    st.altair_chart(readable(chart.properties(height=360)), width="stretch")
    st.caption(f"Słowa kluczowe widzą temat tylko wtedy, gdy padnie słowo z listy; LLM rozumie sens. "
               f"{fmt_pct(metrics['llm_quotes_verbatim'])} cytatów LLM jest dosłownie w opinii, pozostałe aplikacja "
               "pomija. Więcej wzmianek nie znaczy lepiej – poprawność pokazuje ręczna ocena.")

    links = ", ".join(f"[{c['model'].split(' (')[0]}]({c['source']})" for c in costs)
    st.markdown(f"**Modele i ceny.** Klasyczne ML: TF-IDF i regresja logistyczna uczona na "
                f"{fmt_int(metrics['tfidf_train_reviews'])} innych opiniach z Allegro. Gotowy model: "
                f"`{metrics['transformer_model']}`. LLM: `{metrics['llm_model']}` przez Ollamę. Wszystkie metody działały "
                f"lokalnie ({metrics['gpu']}), bez opłat. Koszt przez API liczymy dla najtańszych modeli trzech dostawców, "
                f"ceny z {API_PRICES_CHECKED}: {links}.")
