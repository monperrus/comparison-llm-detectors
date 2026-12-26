"""Score texts with a fine-tuned desklib, in batches sorted by length: the scores of gpu_score.py (difference under 1e-5
on 600 texts), 3 times faster. Next to gpu_score.py: gpu_email_score.py TEXTS MODEL_DIR OUT [LIMIT]"""
import json
import sys
import time

import torch
from gpu_score import desklib_model

texts, model_dir, out = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
with open(texts) as f:
    rows = [json.loads(x) for x in f][:limit]
rows.sort(key=lambda r: len(r["text"]))
tok, model = desklib_model(model_dir)
model = model.to("cuda:0").eval()
t = time.time()
with torch.inference_mode(), open(out, "w") as f:
    i = 0
    while i < len(rows):
        n = 32 if len(rows[i]["text"]) < 1500 else 16
        b = rows[i:i + n]
        i += n
        e = tok([r["text"] for r in b], padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda:0")
        s = torch.sigmoid(model(e["input_ids"], e["attention_mask"]).float()).squeeze(1).tolist()
        f.writelines(json.dumps({"sha": r["sha"], "score": x}) + "\n" for r, x in zip(b, s))
print(f"{len(rows)} texts, {len(rows)/(time.time()-t):.1f} texts/s")
