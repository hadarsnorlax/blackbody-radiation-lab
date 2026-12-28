"""Compare the two 800 C measurements and show how the choice affects hc/k_B.

The first part uses the data only. The temperature-difference and hc/k_B parts use Wien's
approximation as an interpretation; nothing here is fed back into the data as a correction.
"""
import re
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raw_files import OLD_800, RAW, raw_path

C2 = 14387.77                       # hc/k_B [um K]
TEMPS = list(range(800, 1201, 50))
GRID = np.arange(600, 1001, 10.0)
INK, MUTED = "#191919", "#666666"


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


new = raw_path(800)
print("800 C: first (1000 ms) / repeat (87 ms), net counts per nominal ms")
waves = np.r_[np.arange(600, 775, 5.0), np.arange(1015, 1121, 5.0)]
ratio = rate(OLD_800, waves) / rate(new, waves)
for w in (600, 650, 700, 750, 1020, 1060, 1100):
    print(f"  {w} nm  {ratio[waves == w][0]:.3f}   net counts: first {rate(OLD_800, [w])[0] * 1000:6.0f}"
          f"  repeat {rate(new, [w])[0] * 87:6.0f}")
slope, icpt = np.polyfit(1e3 / waves, np.log(ratio), 1)
d_inv = -slope / C2                                  # 1/T_first - 1/T_repeat
print(f"  Wien reading: repeat hotter by {1073.15 - 1 / (1 / 1073.15 + d_inv):.1f} K, remaining scale {np.exp(icpt):.3f}")

print("\nhc/k_B relative to accepted value, one straight line per wavelength")
low = TEMPS[:6]
for name, ts in {"800-1050": low, "800-900": TEMPS[:3], "850-1050": TEMPS[1:6], "850-900": TEMPS[1:3],
                 "950-1050 (18 ms)": TEMPS[3:6], "1100-1200 (1 ms)": TEMPS[6:]}.items():
    repeat = hc_over_k([raw_path(t) for t in ts], ts)
    first = hc_over_k([OLD_800 if t == 800 else raw_path(t) for t in ts], ts)
    print(f"  {name:18s} with repeat {repeat:.3f}" + (f"   with first {first:.3f}" if 800 in ts else ""))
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

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
for path, c, name in ((OLD_800, INK, "First measurement (1000 ms)"), (new, "#f47230", "Repeat (87 ms)")):
    wl, net, ms = load(path)
    y = np.where(wl < 600, np.nan, net / ms)
    a1.semilogy(wl, y, color=c, lw=1.8, label=name)
a1.set(xlabel="Wavelength [nm]", ylabel="Net counts per nominal ms", xlim=(600, 1162))
a1.set_title("Two measurements at 800 °C (gap: saturated)", loc="left", fontsize=11)
a1.legend(frameon=False, loc="lower center")
for part in (waves < 800, waves > 800):
    a2.plot(waves[part], ratio[part], "o-", color="#257de0", ms=4, lw=1.5)
a2.axhline(1, color=MUTED, ls="--", lw=1.2)
a2.text(605, 1.008, "identical measurements", fontsize=9, color=MUTED)
a2.text(890, 0.75, "saturated in\nfirst measurement", fontsize=9, color=MUTED, ha="center")
a2.set(xlabel="Wavelength [nm]", ylabel="First / repeat (counts per nominal ms)", ylim=(0.6, 1.05))
a2.set_title("Their ratio depends on wavelength", loc="left", fontsize=11)
for a in (a1, a2):
    a.grid(color="#e6e6e6", lw=0.7)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RAW.parents[1] / "figures" / "repeat_800C.png", dpi=150)
