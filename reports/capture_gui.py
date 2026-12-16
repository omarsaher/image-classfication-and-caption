"""Screenshots of the bird_app.py GUI for the report.

Opens the real GUI, loads the photos in reports/demo/ through its "Open photo ..." button
(the file dialog is answered by this script), waits for the results and captures only the
application window. Windows only; needs pywin32.

    python reports/capture_gui.py

It stops with an error rather than saving a screenshot without a caption.
"""
import ctypes
import json
import os
import sys
import tkinter as tk
from ctypes import wintypes
from pathlib import Path
from tkinter import filedialog, ttk

import win32gui
import win32ui
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bird_app  # noqa: E402

OUT = Path("reports/figures/gui")
# (screenshot name, photo to open, tick "Colorize even if the photo already has color")
SHOTS = [
    ("01_painted_bunting", "reports/demo/photo_1.jpg", False),
    ("02_cardinal", "reports/demo/photo_2.jpg", False),
    ("03_mallard_bw", "reports/demo/photo_3_bw.jpg", False),
    ("04_cardinal_bw", "reports/demo/photo_4_bw.jpg", False),
    ("05_gull", "reports/demo/photo_5.jpg", False),
    ("06_flycatcher", "reports/demo/photo_6.jpg", False),
    ("07_goldfinch_forced", "reports/demo/photo_7.jpg", True),
]


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


def capture(root, path):
    """Save the window's own pixels (PrintWindow), so nothing else on the desktop is included."""
    root.update()
    hwnd = ctypes.windll.user32.GetAncestor(root.winfo_id(), 2)      # GA_ROOT
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width, height = right - left, bottom - top
    window_dc = win32gui.GetWindowDC(hwnd)
    source = win32ui.CreateDCFromHandle(window_dc)
    memory = source.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    bitmap.CreateCompatibleBitmap(source, width, height)
    memory.SelectObject(bitmap)
    ctypes.windll.user32.PrintWindow(hwnd, memory.GetSafeHdc(), 2)   # PW_RENDERFULLCONTENT
    image = Image.frombuffer("RGB", (width, height), bitmap.GetBitmapBits(True), "raw", "BGRX", 0, 1)
    # Cut off the invisible resize border Windows includes in the window rectangle
    frame = wintypes.RECT()
    ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame))
    image = image.crop((frame.left - left, frame.top - top, frame.right - left, frame.bottom - top))
    image.save(path)
    win32gui.DeleteObject(bitmap.GetHandle())
    memory.DeleteDC()
    source.DeleteDC()
    win32gui.ReleaseDC(hwnd, window_dc)


class Driver:
    def __init__(self, root, records):
        self.root, self.records = root, records
        self.pending = list(SHOTS)
        self.name = self.photo = None

    def find(self, kind, text):
        return next(w for w in widgets(self.root) if isinstance(w, kind) and str(w.cget("text")).startswith(text))

    def status(self):
        bar = next(w for w in widgets(self.root)
                   if isinstance(w, ttk.Label) and str(w.cget("relief")) == "sunken")
        return self.root.getvar(str(bar.cget("textvariable")))

    def start(self):
        capture(self.root, OUT / "00_start.png")
        self.next()

    def next(self):
        if not self.pending:
            self.root.destroy()
            return
        self.name, self.photo, force = self.pending.pop(0)
        checkbox = self.find(ttk.Checkbutton, "Colorize even")
        if force != checkbox.instate(["selected"]):
            checkbox.invoke()
        filedialog.askopenfilename = lambda **kwargs: self.photo
        self.find(ttk.Button, "Open photo").invoke()
        self.root.after(500, self.wait)

    def wait(self):
        if not self.status().startswith("Done"):
            self.root.after(500, self.wait)
            return
        self.root.after(800, self.shoot)

    def shoot(self):
        last = self.records[-1]
        if last["errors"] or not last["caption"]:
            sys.exit(f"{self.name}: not saving a screenshot without a full result ({last['errors']})")
        capture(self.root, OUT / f"{self.name}.png")
        print("captured", self.name, flush=True)
        self.next()


def main():
    os.chdir(ROOT)                      # relative photo paths keep local folders out of the screenshots
    bird_app.Captioner(bird_app.DEFAULT_CAPTIONER, None, "cpu")      # fail now if a model is missing
    OUT.mkdir(parents=True, exist_ok=True)
    ctypes.windll.shcore.SetProcessDpiAwareness(1)

    pipeline = bird_app.Pipeline()
    records = []
    run = pipeline.run

    def recorded_run(path, *a, **kw):
        result = run(path, *a, **kw)
        records.append({"photo": Path(path).name, "black_and_white": result.was_black_and_white,
                        "colorized": result.colorized, "top": result.top, "caption": result.caption,
                        "warning": result.low_confidence_note, "errors": sorted(result.errors)})
        if result.colorized:
            result.final.save(OUT / f"colorized_{Path(path).stem}.jpg", quality=92)
        return result

    pipeline.run = recorded_run

    original_tk = tk.Tk

    class CaptureTk(original_tk):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.geometry("+40+10")
            self.after(1500, Driver(self, records).start)

    tk.Tk = CaptureTk
    bird_app.run_gui(pipeline)
    (OUT / "results.json").write_text(json.dumps(records, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
