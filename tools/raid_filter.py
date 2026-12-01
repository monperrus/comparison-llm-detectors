#!/usr/bin/env python3
"""Stream RAID's train.csv from the Hub and keep the unattacked rows: human texts, and chat models' greedy
generations without repetition penalty. Usage: curl -sSL https://huggingface.co/datasets/liamdugan/raid/resolve/main/train.csv | tools/raid_filter.py data/raid/raid-none.jsonl.gz
(streams: train.csv is 11.8 GB; the output is ~50 MB). prereg/2026-12-01-external-validity.md."""
import csv
import gzip
import json
import sys

csv.field_size_limit(1 << 30)
CHAT = {"chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat"}
r = csv.DictReader(sys.stdin)
n = kept = 0
with gzip.open(sys.argv[1], "wt") as f:
    for row in r:
        n += 1
        if row["attack"] != "none":
            continue
        if row["model"] == "human" or (row["model"] in CHAT and row["decoding"] == "greedy"
                                       and row["repetition_penalty"] == "no"):
            f.write(json.dumps({k: row[k] for k in ("id", "source_id", "model", "domain", "title", "prompt",
                                                    "generation")}) + "\n")
            kept += 1
        if n % 500000 == 0:
            print(f"{n} rows read, {kept} kept", flush=True)
print(f"DONE {n} rows read, {kept} kept", flush=True)
