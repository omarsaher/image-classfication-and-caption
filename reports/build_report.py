"""Turn reports/report.html into reports/report.pdf.

Fills the {{...}} numbers from the JSON files written by make_figures.py,
check_captions.py and check_colorize_effect.py, then prints with Edge.
Needs playwright and pymupdf.

    python reports/build_report.py
"""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPORTS = Path(__file__).resolve().parent
NUMBERS = REPORTS / "figures/report"


def load(name):
    return json.loads((NUMBERS / name).read_text(encoding="utf-8"))


def values():
    birds = load("data_stats.json")["colorization_on_birds"]
    captions = load("app_caption_check.json")
    effect = load("colorize_effect.json")
    change = effect["colorized"] - effect["grayscale"]
    if change > 2:
        reading = "Colorizing helps the classifier, but stays far below real color."
    elif change < -2:
        reading = ("Colorizing <b>hurts</b>: the invented colors mislead the classifier more than "
                   "missing color does. For classification alone it would be better to skip it.")
    else:
        reading = "Colorizing makes little difference to the classifier."
    return {
        "birds_n": birds["n"], "birds_psnr": birds["psnr_model"], "birds_psnr_gray": birds["psnr_gray"],
        "birds_beats": birds["beats_gray_percent"], "birds_color": birds["colorfulness_model"],
        "birds_color_real": birds["colorfulness_real"],
        "cap_n": captions["images"], "cap_bleu4": captions["bleu4"], "cap_rouge": captions["rouge_l"],
        "cap_cider": captions["cider_d"], "cap_distinct": captions["distinct_captions"],
        "effect_n": effect["images"], "effect_real": effect["real color"], "effect_gray": effect["grayscale"],
        "effect_colorized": effect["colorized"], "effect_reading": reading,
    }


def shrink(path):
    """Re-compress the embedded images so the PDF is small enough to upload."""
    import pymupdf

    with pymupdf.open(path) as document:
        cover = document[0]                      # no page number on the cover
        cover.add_redact_annot(pymupdf.Rect(0, cover.rect.height - 40, cover.rect.width, cover.rect.height))
        cover.apply_redactions()
        document.rewrite_images(dpi_threshold=200, dpi_target=150, quality=85)
        data = document.tobytes(garbage=4, deflate=True)
    path.write_bytes(data)


def main():
    html = (REPORTS / "report.html").read_text(encoding="utf-8")
    for key, value in values().items():
        html = html.replace("{{%s}}" % key, str(value))
    left = re.findall(r"\{\{\w+\}\}", html)
    missing = [s for s in re.findall(r'src="([^"]+)"', html) if not (REPORTS / s).is_file()]
    if left or missing:
        sys.exit(f"unfilled: {left}  missing images: {missing}")

    filled = REPORTS / "_report_filled.html"      # beside report.html so relative image paths work
    filled.write_text(html, encoding="utf-8")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            page = browser.new_page()
            page.goto(filled.as_uri(), wait_until="load")
            page.pdf(path=str(REPORTS / "report.pdf"), format="A4", print_background=True,
                     prefer_css_page_size=True, display_header_footer=True, header_template="<span></span>",
                     footer_template='<div style="width:100%;text-align:center;font-size:8px;color:#777">'
                                     '<span class="pageNumber"></span> / <span class="totalPages"></span></div>')
            browser.close()
    finally:
        filled.unlink()
    shrink(REPORTS / "report.pdf")
    print("wrote", REPORTS / "report.pdf")


if __name__ == "__main__":
    main()
