"""Records the live analysis of the products in LIVE_EXAMPLE_IDS (src/config.py), so that the app can show it
where the live analysis cannot run (without a GPU and Ollama, e.g. in Docker).

Needs what the live analysis needs. Run: uv run python record_live.py
"""

import json
import time
from datetime import date

import pandas as pd

from src.ceneo import product_link
from src.config import CENEO_PAUSE, LIVE_EXAMPLE_IDS, LIVE_EXAMPLES, LIVE_REVIEWS
from src.live import analyse_link, unavailable_reason

PRODUCT_KEYS = ["title", "ceneo_rating", "ceneo_reviews", "report", "seconds"]
REVIEW_COLUMNS = ["product_id", "date", "rating", "sentiment", "topics_keywords", "topics_llm"]  # what the page shows


def main() -> None:
    reason = unavailable_reason()
    if reason:
        raise SystemExit(f"Analiza na żywo jest niedostępna: {reason}.")
    examples, reviews = {}, []
    for i, product_id in enumerate(LIVE_EXAMPLE_IDS):
        if i:
            time.sleep(CENEO_PAUSE)
        result = analyse_link(product_link(product_id), lambda done, total: None)
        print(f"  {product_id}  {len(result['reviews'])} z {result['ceneo_reviews']} opinii  "
              f"{result['seconds']:.0f} s  {result['title'][:60]}")
        examples[product_id] = {key: result[key] for key in PRODUCT_KEYS} | {"date": date.today().isoformat()}
        reviews.append(result["reviews"].assign(product_id=product_id))
    pd.concat(reviews, ignore_index=True)[REVIEW_COLUMNS].to_parquet(LIVE_REVIEWS, index=False)
    LIVE_EXAMPLES.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
