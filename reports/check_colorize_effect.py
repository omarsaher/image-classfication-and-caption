"""Does colorizing a black-and-white photo help the classifier?

Classifies 200 validation photos three ways: the real color photo, its grayscale
version, and the grayscale version after the colorizer (inference only).

    python reports/check_colorize_effect.py
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bird_app  # noqa: E402

with open(ROOT / "src/data/original/metadata/metadata.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
val = set(json.loads((ROOT / "splits/val_original_ids.json").read_text())["val_original_ids"])
chosen = random.Random(0).sample(sorted((r for r in rows if r["original_id"] in val), key=lambda r: r["filename"]), 200)

device = bird_app.pick_device()
classify = bird_app.BirdClassifier(bird_app.DEFAULT_CLASSIFIER, device)
colorize = bird_app.Colorizer(bird_app.DEFAULT_COLORIZER, device)
correct = {"real color": 0, "grayscale": 0, "colorized": 0}
for i, row in enumerate(chosen, 1):
    image, _ = bird_app.open_image(ROOT / "src/data/original/images" / row["filename"])
    gray = image.convert("L").convert("RGB")
    for name, version in (("real color", image), ("grayscale", gray), ("colorized", colorize(gray))):
        correct[name] += classify(version, top_k=1)[0][0] == classify.class_names[int(row["label"])]
    if i % 50 == 0:
        print(i, correct, flush=True)

result = {name: round(100 * count / len(chosen), 1) for name, count in correct.items()}
result["images"] = len(chosen)
(ROOT / "reports/figures/report/colorize_effect.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print(json.dumps(result))
