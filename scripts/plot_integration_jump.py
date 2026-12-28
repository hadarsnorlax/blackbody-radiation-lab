"""Show the intensity jump between the 18 ms and 1 ms measurements at one wavelength."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raw_files import raw_path

ROOT = Path(__file__).resolve().parents[1]
C2 = 14387.77          # hc/k_B [um K]
WAVELENGTH = 700.0     # [nm], unsaturated at every temperature
TEMPS = np.arange(800, 1201, 50)
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def net_rate(temp):
    """Return (background-subtracted counts per nominal ms, nominal ms)."""
    path = raw_path(temp)
    with open(path) as f:
        f.readline()
        ms = int(re.search(r"Time:\s*(\d+)ms", f.readline())[1])
    wl, counts = np.loadtxt(path, skiprows=2).T
    background = counts[(wl >= 350) & (wl < 430)].mean()
    signal = counts[np.abs(wl - WAVELENGTH) <= 3].mean()
    return (signal - background) / ms, ms


rate, ms = map(np.array, zip(*(net_rate(t) for t in TEMPS)))
kelvin = TEMPS + 273.15
anchor = list(TEMPS).index(1050)
planck = lambda k: rate[anchor] * np.exp(C2 / (WAVELENGTH / 1e3) * (1 / kelvin[anchor] - 1 / k))

fig, ax = plt.subplots(figsize=(8.5, 5.4), facecolor="#ffffff")
ax.set_facecolor("#ffffff")
grid = np.linspace(790, 1210, 300)
ax.semilogy(grid, planck(grid + 273.15), color=MUTED, lw=2, ls="--",
            label="Planck prediction, anchored at 1050 °C")
ax.semilogy(TEMPS, rate, "o", color=BLUE, ms=9, mec="#ffffff", mew=1.5, label="Measured")
for t, r, m in zip(TEMPS, rate, ms):
    ax.annotate(f"{m} ms", (t, r), xytext=(0, 11) if t >= 1100 else (8, -16), textcoords="offset points",
                ha="center" if t >= 1100 else "left", fontsize=9, color=MUTED)
i = list(TEMPS).index(1100)
low = planck(kelvin[i])
ax.annotate("", (1100, rate[i] * 0.86), (1100, low * 1.05), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
ax.text(1106, np.sqrt(low * rate[i]), f"x{rate[i] / low:.1f}", va="center", fontsize=12, color=INK)
ax.set_xlabel("Furnace temperature [°C]")
ax.set_ylabel("Net counts per ms of nominal integration time")
ax.set_title(f"Intensity at {WAVELENGTH:.0f} nm jumps when the integration time drops to 1 ms",
             loc="left", fontsize=12, color=INK)
ax.set_ylim(10, 1.3e5)
ax.grid(axis="y", color="#e1e0d9", lw=0.7)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "integration_time_jump.png", dpi=160)
print(dict(zip(TEMPS.tolist(), rate.round(1))), "jump", round(rate[i] / low, 2))
