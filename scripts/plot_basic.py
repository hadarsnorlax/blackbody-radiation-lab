"""Basic plots of the raw spectra. No detector correction, no Planck, no fitted factors.

Colour convention in the multi-spectrum plots: hue = integration time, darker = hotter.
Spectra of the same hue are directly comparable without dividing by time.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from raw_files import raw_path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "basic"
TEMPS = list(range(800, 1201, 50))      # furnace [C]
FULL_SCALE = 65535
SAT_MASK = 60000                        # mask saturation with margin, as in apply_corrections.py
BG_WINDOW = (350, 430)                  # [nm], as in apply_corrections.py
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {800: "#f7a072", 850: "#e0601c", 900: "#8f380c",
          950: "#6aabf1", 1000: "#257de0", 1050: "#0e3d7e",
          1100: "#00b894", 1150: "#00876c", 1200: "#005443"}

plt.rcParams.update({"figure.facecolor": "white", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "axes.titlesize": 11})


def load(temp):
    path = raw_path(temp)
    with open(path) as f:
        f.readline()
        ms = int(re.search(r"Time:\s*(\d+)ms", f.readline())[1])
    wl, raw = np.loadtxt(path, skiprows=2)[:-1].T       # the last sample is an artefact
    window = raw[(wl >= BG_WINDOW[0]) & (wl < BG_WINDOW[1])]
    net = np.where(raw >= SAT_MASK, np.nan, raw - window.mean())
    return dict(wl=wl, raw=raw, ms=ms, bg=window.mean(), scatter=window.std(), net=net)


DATA = {t: load(t) for t in TEMPS}
GROUPS = {}
for _t in TEMPS:
    GROUPS.setdefault(DATA[_t]["ms"], []).append(_t)


def label(t):
    return f"{t} °C ({DATA[t]['ms']} ms)"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def at(t, wavelength):
    """Mean net counts within 3 nm of a wavelength (NaN if any point there is saturated)."""
    d = DATA[t]
    return d["net"][np.abs(d["wl"] - wavelength) <= 3].mean()


def raw_each():
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.5), sharex=True, sharey=True)
    for ax, t in zip(axes.flat, TEMPS):
        d = DATA[t]
        ax.plot(d["wl"], d["raw"], color="#257de0", lw=1.5)
        ax.axhline(d["bg"], color=MUTED, lw=1, ls=":")
        sat = d["raw"] >= FULL_SCALE
        if sat.any():
            ax.plot(d["wl"], np.where(sat, d["raw"], np.nan), color="#dc3c3d", lw=4)
            ax.text(d["wl"][sat].min() - 12, 63500, "saturated", color=INK, fontsize=9, ha="right", va="center")
        ax.set_title(f"{t} °C, integration time {d['ms']} ms")
    axes[0, 1].text(350, 62000, "dotted: background level (350-430 nm mean)", fontsize=8.5, color=MUTED)
    axes[0, 0].set_ylim(0, 69000)
    axes[0, 0].set_xlim(340, 1162)
    fig.supxlabel("Wavelength [nm]", fontsize=11)
    fig.supylabel("Raw counts", fontsize=11)
    fig.suptitle("Raw spectrum at each furnace temperature", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, "01_raw_each_temperature.png")


def raw_all():
    fig, ax = plt.subplots(figsize=(11, 6.3))
    for t in TEMPS:
        ax.plot(DATA[t]["wl"], DATA[t]["raw"], color=COLORS[t], lw=1.7, label=label(t))
    ax.axhline(FULL_SCALE, color="#dc3c3d", lw=1, ls="--")
    ax.text(345, FULL_SCALE + 700, "saturation (65535)", fontsize=9, color=MUTED)
    ax.set(xlabel="Wavelength [nm]", ylabel="Raw counts", xlim=(340, 1162), ylim=(0, 70000))
    ax.set_title("Raw spectra as recorded: heights are comparable only within the same integration time (same hue)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=9.5)
    fig.tight_layout()
    save(fig, "02_raw_all.png")


def comparison():
    fig, ax = plt.subplots(figsize=(11, 7))
    for t in TEMPS:
        d = DATA[t]
        y = d["net"] / d["ms"]
        # Start where the signal stays above 5x the background scatter
        weak = np.where((d["net"] < 5 * d["scatter"]) & (d["wl"] < 700))[0]
        y[:weak.max() + 1] = np.nan
        ax.semilogy(d["wl"], y, color=COLORS[t], lw=1.7, ls="--" if d["ms"] == 1 else "-", label=label(t))
        ax.text(690, np.interp(690, d["wl"], y), f"{t}", fontsize=9, color=INK, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1))
    ax.set(xlabel="Wavelength [nm]", ylabel="Net counts per nominal ms", xlim=(440, 1162))
    ax.set_title("All temperatures: background subtracted, divided by nominal integration time\n"
                 "Dashed (1 ms) spectra are about 9x too bright relative to the others; compare them only with each other")
    ax.legend(loc="lower center", bbox_to_anchor=(0.6, 0.0), ncols=2, fontsize=9.5)
    fig.text(0.01, 0.01, "Not corrected for detector sensitivity: the peaks, the dip near 920 nm and the fall above "
             "950 nm are instrumental. Gaps at 1200 °C: saturated.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    save(fig, "03_comparison_all_normalized.png")


def by_group():
    groups = {ms: ts for ms, ts in GROUPS.items() if len(ts) > 1}
    fig, axes = plt.subplots(1, len(groups), figsize=(14, 5), sharey=True)
    for ax, (ms, ts) in zip(axes, groups.items()):
        for t in ts:
            ax.plot(DATA[t]["wl"], DATA[t]["net"], color=COLORS[t], lw=1.7, label=f"{t} °C")
        ax.set_title(f"Integration time {ms} ms")
        ax.set(xlabel="Wavelength [nm]", xlim=(340, 1162))
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Net counts (background subtracted)")
    axes[-1].text(355, 44500, "1200 °C gaps:\nsaturated", fontsize=9, color=MUTED)
    fig.suptitle("Spectra grouped by integration time: no time normalisation needed", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, "04_net_by_integration_time.png")


def versus_temperature():
    fig, ax = plt.subplots(figsize=(10.5, 7))
    waves = {600: "#84b9f3", 700: "#338ced", 850: "#1757ac", 1000: "#191919"}
    short = np.array([DATA[t]["ms"] == 1 for t in TEMPS])
    temps = np.array(TEMPS)
    print("Net counts per nominal ms, and growth factor of each 50 C step")
    for (w, c), marker in zip(waves.items(), "osD^"):
        y = np.array([at(t, w) / DATA[t]["ms"] for t in TEMPS])
        step = y[1:] / y[:-1]
        print(f"  {w} nm", dict(zip(TEMPS, y.round(1).tolist())), step.round(2).tolist())
        ax.semilogy(temps[~short], y[~short], ls="none", marker=marker, color=c, ms=9, mec="white", label=f"{w} nm")
        ax.semilogy(temps[short], y[short], ls="none", marker=marker, mfc="#f0f0f0", mec=c, mew=2, ms=8)
    ax.axvspan(1075, 1215, color="#f0f0f0", zorder=0)       # the 1 ms measurements
    ax.axvline(925, color=MUTED, lw=1, ls=":")              # 87 ms / 18 ms boundary
    for ms, ts in GROUPS.items():
        ax.text(np.mean(ts), 1.4e5, f"{ms} ms", ha="center", va="center", fontsize=10, color=INK)
    ax.set(xlabel="Furnace temperature [°C]", ylabel="Net counts per nominal ms (log scale)",
           xlim=(785, 1215), ylim=(2.5, 2.2e5))
    ax.set_title("Signal vs. temperature at fixed wavelengths")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.tight_layout()
    save(fig, "05_signal_vs_temperature.png")


def background():
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.axvspan(*BG_WINDOW, color="#f3f3f3", zorder=0)
    for t in TEMPS:
        d = DATA[t]
        ax.plot(d["wl"], d["raw"], color=COLORS[t], lw=1.2, label=label(t))
        print(f"{t} C  {d['ms']:5d} ms  background {d['bg']:.0f}, scatter {d['scatter']:.0f}")
    ax.text(390, 3420, "background window", ha="center", fontsize=9.5, color=MUTED)
    ax.set(xlabel="Wavelength [nm]", ylabel="Raw counts", xlim=(340, 520), ylim=(1600, 3500))
    ax.set_title("Background at short wavelengths")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9.5)
    fig.tight_layout()
    save(fig, "06_background.png")


if __name__ == "__main__":
    for plot in (raw_each, raw_all, comparison, by_group, versus_temperature, background):
        plot()
