"""Make printable ArUco markers for the lens holder (id 0) and the iron (id 1).

Run:  python scripts/make_markers.py --mm 30

Writes out/markers/marker_<id>.png at 300 dpi with a white border. Print at
100% scale (no "fit to page"), then measure the black square with a ruler and
pass that number to live.py as --lens-mm so the gap shows in millimetres.

Placement:
  * Lens marker: flat on the lens holder, facing the camera.
  * Iron marker: wrap/stick it on the HANDLE, not the metal shaft. White paper
    right next to the shaft can merge with the tip detector's metal mask.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iron_glass.vision.markers import IRON_ID, LENS_ID, MarkerDetector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mm", type=float, default=30.0, help="side length of the black square in mm")
    ap.add_argument("--ids", type=int, nargs="+", default=[LENS_ID, IRON_ID])
    ap.add_argument("--out", default=str(ROOT / "out" / "markers"))
    args = ap.parse_args()

    dpi = 300
    side = int(round(args.mm / 25.4 * dpi))
    border = side // 4
    det = MarkerDetector()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in args.ids:
        img = det.render(i, side)
        img = cv2.copyMakeBorder(img, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
        label = {LENS_ID: "lens", IRON_ID: "iron"}.get(i, f"id{i}")
        cv2.putText(img, f"{label} id={i} {args.mm:g}mm", (border, img.shape[0] - border // 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * dpi / 150, 0, 1)
        p = out / f"marker_{i}_{label}.png"
        ok, buf = cv2.imencode(".png", img)
        p.write_bytes(_png_with_dpi(buf.tobytes(), dpi) if ok else b"")
        print(f"wrote {p}")


def _png_with_dpi(png: bytes, dpi: int) -> bytes:
    """Insert a pHYs chunk so printers use the right physical size."""
    import struct
    import zlib
    ppm = int(round(dpi / 0.0254))
    data = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + data + struct.pack(">I", zlib.crc32(data) & 0xFFFFFFFF)
    return png[:33] + chunk + png[33:]  # after the 8-byte signature + 25-byte IHDR


if __name__ == "__main__":
    np.random.seed(0)
    main()
