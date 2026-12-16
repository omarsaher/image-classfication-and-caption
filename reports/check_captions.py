"""Score the captions bird_app.py writes against the human captions.

A quick check that the app's weights are the trained ones: 200 validation photos
(never used for training), beam 3, same metric code as the captioning task.

    python reports/check_captions.py
"""
import csv
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bird_app  # noqa: E402
from src.captioning.metrics import caption_metrics  # noqa: E402
from src.captioning.text import split_captions, tokenize  # noqa: E402

with open(ROOT / "src/data/original/metadata/metadata.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
val = set(json.loads((ROOT / "splits/val_original_ids.json").read_text())["val_original_ids"])
chosen = random.Random(0).sample(sorted((r for r in rows if r["original_id"] in val), key=lambda r: r["filename"]), 200)

captioner = bird_app.Captioner(bird_app.DEFAULT_CAPTIONER, None, bird_app.pick_device())
candidates, references, start = [], [], time.time()
for i, row in enumerate(chosen, 1):
    image, _ = bird_app.open_image(ROOT / "src/data/original/images" / row["filename"])
    candidates.append(tokenize(captioner(image)))
    references.append([tokenize(c) for c in split_captions(row["description"])])
    if i % 50 == 0:
        print(f"{i}/200  {(time.time() - start) / i:.2f} s per image", flush=True)

result = {key: round(float(value), 3) for key, value in caption_metrics(candidates, references).items()}
result.update(images=len(chosen), distinct_captions=len({" ".join(c) for c in candidates}))
(ROOT / "reports/figures/report/app_caption_check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print(json.dumps(result))
