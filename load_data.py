# download_dataset.py

from datasets import load_dataset
import json

dataset = load_dataset(
    "yahma/alpaca-cleaned",
    split="train[:1000]"
)

with open(
    "data/alpaca_data.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        list(dataset),
        f,
        ensure_ascii=False,
        indent=2
    )

print("saved")