"""hc/k_B from ln S against 1/T (Wien), scale factors between neighbours, and the 920 nm dip.

These are results and checks; nothing here is fed back into the data as a correction.
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C2 = 14387.77                       # hc/k_B [um K]
TEMPS = list(range(800, 1201, 50))
GRID = np.arange(600, 1001, 10.0)


def raw_path(temp):
    return ROOT / "data" / "raw" / f"{temp}C.SSM"


@lru_cache                          # the Monte Carlo below reuses the same files
def load(path, window=(350, 430)):
    with open(path) as f:
        f.readline()
        ms = int(re.search(r"Time:\s*(\d+)ms", f.readline())[1])
    wl, raw = np.loadtxt(path, skiprows=2)[:-1].T
    bg = raw[(wl >= window[0]) & (wl < window[1])].mean()
    return wl, np.where(raw >= 60000, np.nan, raw - bg), ms


def rate(path, waves, window=(350, 430)):
    return _rate(path, tuple(waves), window)


@lru_cache
def _rate(path, waves, window):
    """Net counts per nominal ms, averaged within 3 nm of each wavelength."""
    wl, net, ms = load(path, window)
    return np.array([net[np.abs(wl - w) <= 3].mean() for w in waves]) / ms


def hc_over_k(paths, temps, window=(350, 430), waves=GRID):
    """Mean over wavelengths of the slope of ln S against 1/T, divided by the accepted hc/k_B."""
    y = np.log([rate(p, waves, window) for p in paths])
    x = 1 / (np.asarray(temps) + 273.15)
    out = []
    for j, w in enumerate(waves):
        ok = np.isfinite(y[:, j])
        if ok.sum() > 1:
            out.append(-np.polyfit(x[ok], y[ok, j], 1)[0] * w / 1e3 / C2)
    return np.mean(out)


print("hc/k_B relative to accepted value, one straight line per wavelength")
low = TEMPS[:6]
for name, ts in {"800-1050": low, "800-900": TEMPS[:3], "850-1050": TEMPS[1:6], "850-900": TEMPS[1:3],
                 "950-1050 (18 ms)": TEMPS[3:6], "1100-1200 (1 ms)": TEMPS[6:]}.items():
    print(f"  {name:18s} {hc_over_k([raw_path(t) for t in ts], ts):.3f}")
paths = [raw_path(t) for t in low]
print("  background window, 800-1050:", {w: round(float(hc_over_k(paths, low, w)), 4)
                                         for w in ((345, 380), (350, 430), (400, 450))})
rng = np.random.default_rng(0)
mc = lambda ts: np.std([hc_over_k([raw_path(t) for t in ts], ts + rng.normal(0, 1, len(ts))) for _ in range(150)])
print(f"  furnace reading +-1 C: 800-1050 {mc(low):.4f}, 950-1050 {mc(TEMPS[3:6]):.4f}")

print("\nScale factor and hc/k_B between neighbours, 600-1000 nm")
for a, b in zip(TEMPS, TEMPS[1:]):
    r = np.log(rate(raw_path(b), GRID) / rate(raw_path(a), GRID))
    ok = np.isfinite(r)
    s, c = np.polyfit(1e3 / GRID[ok], r[ok], 1)
    print(f"  {a}->{b}: scale {np.exp(c):.2f}, hc/k {s / (1 / (a + 273.15) - 1 / (b + 273.15)) / C2:.3f}")

print("\nDip at 920 nm: measured/Planck relative to the line between 890 and 940 nm")
for t in TEMPS[:-1]:
    lam = np.array([.890, .920, .940])
    q = rate(raw_path(t), lam * 1e3) * lam ** 5 * (np.exp(C2 / lam / (t + 273.15)) - 1)
    print(f"  {t}: {q[1] / np.interp(.920, lam[[0, 2]], q[[0, 2]]):.3f}")
