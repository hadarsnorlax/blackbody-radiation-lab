"""Apply the instrument corrections one at a time and compare with Planck.

Assumption: the tungsten is at the furnace temperature. Nothing is fitted to Planck. The only
free number is one global constant, fixed at 1000 C and 700 nm, because the absolute optical
throughput is unknown.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raw_files import raw_path

ROOT = Path(__file__).resolve().parents[1]
C2 = 14387.77                       # hc/k_B [um K]
TEMPS = list(range(800, 1201, 50))  # furnace [C]
GRID = np.arange(600, 1001, 10.0)   # [nm]
I700 = int(np.where(GRID == 700)[0][0])
INK, MUTED, COLORS = "#191919", "#666666", ["#257de0", "#f47230", "#00b894"]


def load(temp):
    """Return raw counts on GRID, background, nominal integration time [ms]."""
    path = raw_path(temp)
    with open(path) as f:
        f.readline()
        ms = int(re.search(r"Time:\s*(\d+)ms", f.readline())[1])
    wl, counts = np.loadtxt(path, skiprows=2).T
    bg_window = counts[(wl >= 350) & (wl < 430)]
    counts = np.where(counts >= 60000, np.nan, counts)     # mask saturation with margin
    raw = np.array([counts[np.abs(wl - g) <= 3].mean() for g in GRID])
    return raw, bg_window.mean(), bg_window.std(), ms


def planck(temp_c):
    lam = GRID / 1e3
    return lam ** -5 / (np.exp(C2 / (lam * (temp_c + 273.15))) - 1)


def curve(name):
    wl, r = np.loadtxt(ROOT / "data" / "reference" / name, delimiter=",", skiprows=1).T
    r = np.interp(GRID, wl, r)
    return r / r[I700]


DETECTORS = {"Sony ILX511": curve("sony_ilx511_sensitivity.csv"),
             "Sony ILX511B": curve("sony_ilx511b_sensitivity.csv"),
             "StellarNet typical": curve("stellarnet_typical_efficiency.csv")}
data = {t: load(t) for t in TEMPS}


def show(label, values, fmt="{:8.2f}"):
    print(f"{label:34s}" + "".join(fmt.format(v) for v in values))


print("Background (mean, scatter) and signal at 700 nm")
for t in TEMPS:
    raw, bg, sd, ms = data[t]
    print(f"  {t} C  {ms:5d} ms  bg {bg:6.0f} +- {sd:4.0f}  raw {raw[I700]:6.0f}")

print("\nTime correction, 700 nm: measured / Planck, 1000 C = 1")
show("furnace [C]", TEMPS, "{:8d}")
b = np.array([planck(t)[I700] for t in TEMPS])
raw7, bg, ms = (np.array([data[t][k] if k else data[t][0][I700] for t in TEMPS]) for k in (0, 1, 3))
steps = {"raw counts": raw7, "- background": raw7 - bg, "- background, / time": (raw7 - bg) / ms}
for name, v in steps.items():
    q = v / b
    show(name, q / q[TEMPS.index(1000)], "{:8.3f}")

print("\nDetector correction, 1000 C: measured / Planck, 700 nm = 1")
idx = [int(np.where(GRID == w)[0][0]) for w in (600, 650, 700, 750, 800, 850, 900, 920, 940, 1000)]
show("wavelength [nm]", GRID[idx], "{:8.0f}")
shape = (data[1000][0] - data[1000][1]) / planck(1000)
shape /= shape[I700]
show("no detector correction", shape[idx])
for name, r in DETECTORS.items():
    show(name, (shape / r)[idx])
print("\nMax/min over 600-900 nm (1 = perfect):")
m = GRID <= 900
for name, r in {"no detector correction": 1.0, **DETECTORS}.items():
    q = (shape / r)[m]
    print(f"  {name:26s}{q.max() / q.min():6.2f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5), facecolor="white")
net = data[1000][0] - data[1000][1]
a1.semilogy(GRID, planck(1000) / planck(1000)[I700], color=INK, lw=2, ls="--", label="Planck, 1000 °C")
a1.semilogy(GRID, net / net[I700], color=MUTED, lw=2, label="Measured, no detector correction")
for (name, r), c in zip(DETECTORS.items(), COLORS):
    a1.semilogy(GRID, net / net[I700] / r, color=c, lw=2, label=f"Corrected: {name}")
a1.set(xlabel="Wavelength [nm]", ylabel="Intensity relative to 700 nm")
a1.set_title("Detector sensitivity correction, 1000 °C", loc="left", fontsize=11)
q = steps["- background, / time"]
j = TEMPS.index(1000)
a2.semilogy(TEMPS, b / b[j], color=INK, lw=2, ls="--", label="Planck at furnace temperature")
v = steps["- background"]
a2.semilogy(TEMPS, v / v[j], "s", color=MUTED, ms=8, label="Background removed only")
a2.semilogy(TEMPS, q / q[j], "o", color=COLORS[0], ms=9, label="Background removed, divided by nominal time")
a2.set(xlabel="Furnace temperature [°C]", ylabel="Intensity relative to 1000 °C")
a2.set_title("Integration time correction, 700 nm", loc="left", fontsize=11)
for a in (a1, a2):
    a.grid(axis="y", color="#e6e6e6", lw=0.7)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "corrections_step_by_step.png", dpi=150)
