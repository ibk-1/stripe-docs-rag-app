import requests
import os
from pathlib import Path
import json

BASE_URL = "https://docs.stripe.com"

DOC_LINKS = [
    "/testing.md",
    "/api.md",
    "/payouts.md",
    "/connect.md",
    "/payments/checkout.md",
    "/payments/payment-intents.md",
    # add more progressively
]

OUTPUT_DIR = Path("data/raw/stripe_docs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_markdown(url: str) -> str:
    response = requests.get(url)
    response.raise_for_status()
    return response.text


def save_doc(content: str, filename: str):
    filepath = OUTPUT_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    for link in DOC_LINKS:
        full_url = BASE_URL + link
        try:
            print(f"Fetching: {full_url}")
            content = fetch_markdown(full_url)

            filename = link.strip("/").replace("/", "_")
            save_doc(content, f"{filename}.md")

        except Exception as e:
            print(f"Error fetching {full_url}: {e}")


if __name__ == "__main__":
    main()