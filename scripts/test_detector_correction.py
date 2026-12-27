"""Compare ways of removing the detector response before extracting temperature.

For each spectrum, fit ln(S * lambda^5 / R) = a - c2 / (lambda T). The amplitude a is
free, so the unknown exposure of the 1 ms files does not affect T.
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C2 = 14387.77                       # hc/k_B [um K]
TEMPS = list(range(800, 1201, 50))  # furnace [C]
GRID = np.arange(600, 1001, 10.0)   # [nm]


def load(temp):
    path = ROOT / "data" / "raw" / f"{temp}C.SSM"
    wl, counts = np.loadtxt(path, skiprows=2).T
    bg = counts[(wl >= 350) & (wl < 430)].mean()
    net = np.where(counts >= 60000, np.nan, counts - bg)   # mask saturation with margin
    return np.array([net[np.abs(wl - g) <= 3].mean() for g in GRID])


def planck(temp_c):
    lam = GRID / 1e3
    return lam ** -5 * np.exp(-C2 / (lam * (temp_c + 273.15)))


def fit_temperature(signal, response, lo=600, hi=1000):
    lam = GRID / 1e3
    ok = np.isfinite(signal) & np.isfinite(response) & (GRID >= lo) & (GRID <= hi)
    slope, icpt = np.polyfit(1 / lam[ok], np.log(signal[ok] * lam[ok] ** 5 / response[ok]), 1)
    resid = np.log(signal[ok] * lam[ok] ** 5 / response[ok]) - slope / lam[ok] - icpt
    return -C2 / slope - 273.15, resid.std()


def curve(name):
    return np.interp(GRID, *np.loadtxt(ROOT / "data" / "reference" / name, delimiter=",", skiprows=1).T)


signals = {t: load(t) for t in TEMPS}
responses = {
    "no correction": np.ones_like(GRID),
    "Sony curve": curve("sony_ilx511_sensitivity.csv"),
    "Sony, per photon": curve("sony_ilx511_sensitivity.csv") * GRID,
    "StellarNet curve": curve("stellarnet_typical_efficiency.csv"),
}
for ref in (900, 1000, 1100, 1150):
    responses[f"self-cal @{ref}C"] = signals[ref] / planck(ref)

for lo, hi in ((600, 1000), (600, 850)):
    print(f"\nFitted T [C], {lo}-{hi} nm (rms of ln residual)")
    print(f"{'furnace':18s}" + "".join(f"{t:>13d}" for t in TEMPS))
    for name, resp in responses.items():
        cells = (fit_temperature(signals[t], resp, lo, hi) for t in TEMPS)
        print(f"{name:18s}" + "".join(f"{t:6.0f} ({r:.3f})" for t, r in cells))
