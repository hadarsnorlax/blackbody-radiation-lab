"""Extract the published detector sensitivity curves from the vector graphics in the PDFs."""
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "docs" / "references"
OUT = ROOT / "data" / "reference"


def segment_midpoints(pdf, page, box, max_width):
    """Midpoints of the short stroked segments that make up the plotted curve."""
    x0, x1, y0, y1 = box
    pts = []
    for d in pymupdf.open(REF / pdf)[page].get_drawings():
        r = d["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if d["type"] == "f" and len(d["items"]) in (8, 11) and 4.5 < r.width < max_width \
                and x0 < cx < x1 and y0 - 1 < cy < y1:
            pts.append((cx, cy))
    return np.array(sorted(pts))


# Axis frames (in PDF points) read from the plot borders.
s = segment_midpoints("ILX511 sensor sony.pdf", 7, (188, 439.6, 109.2, 279), 7)
sony = np.c_[400 + (s[:, 0] - 187.6) / 252.0 * 600, (280.2 - s[:, 1]) / 171.0]
t = segment_midpoints("StellarNet-Typical-Detector-Efficiency-Curve.pdf", 0, (146, 711, 130, 500), 30)
stellar = np.c_[200 + (t[:, 0] - 145.8) / 565.9 * 900, (501.4 - t[:, 1]) / 371.4]

# The ILX511B curve is one bezier path: sample it densely.
page = pymupdf.open(REF / "ILX511B sensor sony.pdf")[11]
path = next(d for d in page.get_drawings() if len(d["items"]) == 24 and d["items"][0][0] == "c")
u = np.linspace(0, 1, 15)[:, None]
b = []
for _, *p in path["items"]:
    p = np.array([(q.x, q.y) for q in p])
    b.append((1 - u) ** 3 * p[0] + 3 * u * (1 - u) ** 2 * p[1] + 3 * u ** 2 * (1 - u) * p[2] + u ** 3 * p[3])
b = np.vstack(b)
b = b[np.unique(b[:, 0], return_index=True)[1]]
sony_b = np.c_[400 + (b[:, 0] - 174.4) / 306.8 * 600, (358.9 - b[:, 1]) / 218.1]

OUT.mkdir(parents=True, exist_ok=True)
for name, c in (("sony_ilx511_sensitivity.csv", sony), ("sony_ilx511b_sensitivity.csv", sony_b),
                ("stellarnet_typical_efficiency.csv", stellar)):
    np.savetxt(OUT / name, c, delimiter=",", fmt="%.4f", header="wavelength_nm,relative_sensitivity", comments="")

vis = stellar[stellar[:, 0] > 402]          # part of the StellarNet curve above the UV coating
n = min(len(sony), len(vis))
diff = vis[:n, 1] - sony[:n, 1]
print("segments: Sony", len(sony), "StellarNet >400 nm", len(vis))
print("same segment index -> max |sensitivity difference| = %.3f" % np.abs(diff).max())
for i in range(0, n, 6):
    print(f"segment {i:2d}: Sony {sony[i,0]:6.0f} nm {sony[i,1]:.3f} | StellarNet {vis[i,0]:6.0f} nm {vis[i,1]:.3f}")
