"""All agreed analysis methods (docs/analysis_plan.md): prints the tables and draws figures/analysis/.

Order as in the plan: 3b, 1a, 1b, 2b, 3a, summary, 4.
Wavelength range, step, error estimate and the 1000 C reference were fixed before looking at the results. Two
choices were made afterwards: equal weights in 1b/2b (both weightings are printed) and showing 1200 C as an extra
reference in 3b. Nothing is tuned to Planck. The furnace temperature is an upper limit for the
tungsten temperature; wherever it is inserted as T, this is an assumption.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from plot_basic import COLORS, DATA, GROUPS, INK, MUTED, ROOT, TEMPS

OUT = ROOT / "figures" / "analysis"
C2 = 14387.77                               # accepted hc/k [um K]
GRID = np.arange(600, 1001, 10.0)           # agreed range and step [nm]
LAM = GRID / 1e3                            # [um]
KELVIN = {t: t + 273.15 for t in TEMPS}
REFERENCE, SECOND_REFERENCE = 1000, 900     # furnace [C]
FURNACE_READING = 1.0                       # reading error [K]
SAT_MARGIN = 5                              # drop points closer than this to a saturated sample [nm]
SHORT, LONG = (620, 650, 680), 990          # 1b wavelengths [nm], unsaturated at 1200 C
HALF_BAND = 20                              # 2b: bands are 40 nm wide
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MARK = {87: "o", 18: "s", 1: "^"}           # integration time [ms]


# ---------------------------------------------------------------- data
def prepare(t):
    """Net counts with saturated samples and their margin removed; sigma of a single sample on GRID."""
    wl, net = DATA[t]["wl"], DATA[t]["net"].copy()
    for w in wl[np.isnan(net)]:
        net[np.abs(wl - w) < SAT_MARGIN] = np.nan
    rms = []
    for g in GRID:                          # scatter around a local parabola, +-5 nm
        m = np.abs(wl - g) <= 5
        x, y = wl[m] - g, net[m]
        rms.append(np.nan if np.isnan(y).any() else
                   np.sqrt(np.sum((y - np.polyval(np.polyfit(x, y, 2), x)) ** 2) / (m.sum() - 3)))
    rms = np.array(rms)                     # running median over 5 grid points steadies the estimate
    sigma = np.array([np.nan if np.isnan(rms[i]) else np.nanmedian(rms[max(0, i - 2):i + 3])
                      for i in range(len(GRID))])
    n = np.interp(GRID, wl, net)
    n[np.isnan(sigma)] = np.nan
    return wl, net, n, sigma


PREP = {t: prepare(t) for t in TEMPS}
N = {t: PREP[t][2] for t in TEMPS}
REL = {t: PREP[t][3] / PREP[t][2] for t in TEMPS}   # relative error of one sample


def curve(name, wave=GRID):
    wl, r = np.loadtxt(ROOT / "data" / "reference" / name, delimiter=",", skiprows=1).T
    return np.interp(wave, wl, r) / np.interp(700, wl, r)


DETECTORS = {"ILX511": "sony_ilx511_sensitivity.csv", "ILX511B": "sony_ilx511b_sensitivity.csv"}


def planck(lam, kelvin):
    """Shape only, lam in um."""
    return lam ** -5 / np.expm1(C2 / (lam * kelvin))


def line(x, y, s):
    """Weighted straight line. Returns slope, intercept, slope error (enlarged if chi2/dof > 1), chi2/dof."""
    ok = np.isfinite(y) & np.isfinite(s)
    x, y, w = np.asarray(x)[ok], np.asarray(y)[ok], 1 / np.asarray(s)[ok] ** 2
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - xm) ** 2)
    b = np.sum(w * (x - xm) * (y - ym)) / sxx
    a = ym - b * xm
    chi = np.sum(w * (y - a - b * x) ** 2) / (len(x) - 2)
    return b, a, np.sqrt(max(1, chi) / sxx), chi


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def heading(fig, title, note):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.008, note, fontsize=9, color=MUTED)


def furnace_plot(ax, series, ylabel=True):
    """Extracted minus furnace temperature. series: (label, colour, marker, {t: (T, error)})."""
    ax.axhline(0, color=INK, lw=1.2)
    lo, hi = ax.get_ylim()
    for k, (name, color, marker, res) in enumerate(series):
        x = np.array(list(res)) + (k - (len(series) - 1) / 2) * 6
        y = [res[t][0] - t for t in res]
        ax.errorbar(x, y, [res[t][1] for t in res], color=color, marker=marker, ms=8, lw=0, elinewidth=1.5,
                    capsize=3, mec="white", label=name)
    ax.set_xticks(TEMPS)
    ax.set_xlabel("Furnace temperature [°C]")
    if ylabel:
        ax.set_ylabel("Extracted T minus furnace T [°C]")
    ax.legend(loc="best", fontsize=9.5)


# ---------------------------------------------------------------- 3b
def method_3b():
    x = 1 / LAM
    log = {(t, r): (np.log(N[t] / N[r]), np.hypot(REL[t], REL[r])) for t in TEMPS for r in TEMPS if t != r}
    res, chi = {}, {}
    for r in TEMPS:
        res[r] = {}
        for t in TEMPS:
            if t == r:
                continue
            b, _, e, c = line(x, *log[t, r])
            kelvin = 1 / (1 / KELVIN[r] - b / C2)
            res[r][t], chi[t, r] = (kelvin - 273.15, e * kelvin ** 2 / C2), c
    print("3b. Temperature from the slope of ln[N(T)/N(T0)] against 1/lambda, T0 = furnace reading [C]")
    print("  furnace   T(ref 1000) error  chi2/dof   T(ref 900) error")
    for t in TEMPS:
        a, b = (res[r].get(t, (np.nan, np.nan)) for r in (REFERENCE, SECOND_REFERENCE))
        print(f"  {t:6d} {a[0]:10.1f} {a[1]:7.1f} {chi.get((t, REFERENCE), np.nan):8.1f} {b[0]:13.1f} {b[1]:7.1f}")
    print("  Every reference (rows), T - furnace [C] (columns 800...1200)")
    for r in TEMPS:
        print(f"  {r:6d}", " ".join(f"{res[r][t][0] - t:7.1f}" if t != r else "      -" for t in TEMPS))

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.6), sharex=True)
    for ax, t in zip(axes.flat, [t for t in TEMPS if t != REFERENCE]):
        y, s = log[t, REFERENCE]
        b, a, _, _ = line(x, y, s)
        slope = -C2 * (1 / KELVIN[t] - 1 / KELVIN[REFERENCE])
        ax.plot(x, y, "o", color=BLUE, ms=5, mec="white", mew=0.5, label="measured")
        ax.plot(x, a + b * x, color=ORANGE, lw=2, label="fitted line")
        mid = np.nanmean(np.where(np.isfinite(y), x, np.nan))
        ax.plot(x, a + b * mid + slope * (x - mid), color=INK, lw=1.2, ls="--", label="slope if T = furnace")
        ax.set_title(f"{t} °C furnace: extracted {res[REFERENCE][t][0]:.0f} °C")
    axes[0, 0].legend(fontsize=9)
    fig.supxlabel("1 / λ  [1/µm]", fontsize=11, y=0.045)
    fig.supylabel("ln of intensity ratio:  ln [ I(T) / I(1000 °C) ]", fontsize=11)
    heading(fig, "Intensity ratio of each spectrum to the 1000 °C spectrum, against 1/λ: the slope gives the temperature",
            "The height of the line is not used (unknown scale). 1200 °C: saturated wavelengths removed.")
    fig.tight_layout(rect=(0.012, 0.035, 1, 1))
    save(fig, "3b_1_ln_ratio_lines.png")

    fig, ax = plt.subplots(figsize=(9, 5.6))
    furnace_plot(ax, [(f"reference {REFERENCE} °C", BLUE, "o", res[REFERENCE]),
                      (f"reference {SECOND_REFERENCE} °C", ORANGE, "s", res[SECOND_REFERENCE]),
                      ("reference 1200 °C", AQUA, "D", res[1200])])
    heading(fig, "Method 3b: extracted temperature compared with the furnace",
            "Zero line: extracted = furnace. Above zero contradicts the furnace as an upper limit.\nBars: fit error only. The reference changes the height, hardly the pattern.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "3b_2_temperature_vs_furnace.png")
    return res


# ---------------------------------------------------------------- 1a
def method_1a():
    pairs = [(a, b) for ts in GROUPS.values() for a, b in combinations(ts, 2)]
    print("\n1a. hc/k from one wavelength and two temperatures, same integration time. Accepted 14388 um K")
    print("  pair        mean   noise err  1 K err  mean/accepted  chi2/(n-1)   n   spread between wavelengths %")
    out = {}
    for t1, t2 in pairs:
        d = 1 / KELVIN[t1] - 1 / KELVIN[t2]
        x = LAM * np.log(N[t2] / N[t1]) / d
        s = LAM / d * np.hypot(REL[t1], REL[t2])
        ok = np.isfinite(x)
        w = 1 / s[ok] ** 2
        mean = np.average(x[ok], weights=w)
        chi = np.sum(w * (x[ok] - mean) ** 2) / (ok.sum() - 1)
        noise = np.sqrt(max(1, chi) / w.sum())
        temp = mean * FURNACE_READING * np.hypot(KELVIN[t1] ** -2, KELVIN[t2] ** -2) / d
        out[t1, t2] = dict(x=x, s=s, mean=mean, err=np.hypot(noise, temp), chi=chi)
        print(f"  {t1}/{t2:4d} {mean:9.0f} {noise:8.0f} {temp:9.0f} {mean / C2:12.3f} {chi:13.1f} {ok.sum():5d}"
              f" {100 * x[ok].std(ddof=1) / mean:10.1f}")

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11))
    for ax, (t1, t2) in zip(axes.flat, pairs):
        ax.plot(GRID, N[t2] / N[t1], "o", color=BLUE, ms=5, mec="white", mew=0.5, label="measurement")
        ax.plot(GRID, planck(LAM, KELVIN[t2]) / planck(LAM, KELVIN[t1]), color=INK, lw=1.8,
                label="Planck's law at the furnace temperatures")
        ax.set_title(f"Heating from {t1} °C to {t2} °C")
        ax.set(ylim=(1, None), xlabel="Wavelength λ [nm]", ylabel=f"Intensity ratio  I({t2} °C) / I({t1} °C)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncols=2, fontsize=10.5)
    heading(fig, "Ratio of the light intensities at two furnace temperatures, at each wavelength",
            "I = measured counts after background subtraction. A ratio of 2 means twice as much light after heating. "
            "Heating strengthens short wavelengths more, so the ratio falls with λ.\n"
            "Both spectra of a pair have the same integration time. Gaps: detector saturated at 1200 °C.")
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    save(fig, "1a_1_ratio_vs_wavelength.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True)
    for ax, (ms, ts) in zip(axes, GROUPS.items()):
        for (t1, t2), c, m in zip(combinations(ts, 2), (BLUE, ORANGE, AQUA), "osD"):
            o = out[t1, t2]
            ax.errorbar(GRID, o["x"], o["s"], color=c, marker=m, ms=5, lw=0, elinewidth=1, mec="white", mew=0.5,
                        label=f"{t1} & {t2} °C: {o['mean']:.0f} ± {o['err']:.0f}")
            ax.axhline(o["mean"], color=c, lw=1.5)
        ax.axhline(C2, color=INK, lw=1.8, ls="--")
        ax.set_title(f"Furnace {ts[0]}-{ts[-1]} °C (integration time {ms} ms)")
        ax.set_xlabel("Wavelength λ [nm]")
        ax.legend(fontsize=9.5, loc="lower left", title="temperature pair: weighted mean ± error")
    axes[0].set_ylim(7000, 18200)
    axes[0].text(1000, C2 - 90, "accepted 14388", ha="right", va="top", fontsize=9, color=INK)
    axes[0].set_ylabel("hc/k [µm K]")
    heading(fig, "hc/k from the intensity ratio of two temperatures, calculated at each wavelength",
            "Lines: weighted means. Errors in the legend include 1 °C in each furnace reading, but not a tungsten colder than the furnace.")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "1a_2_hc_over_k.png")

    # all 36 pairs from the slope: the unknown scale factor enters only the intercept
    ratio = np.full((9, 9), np.nan)
    for i, j in combinations(range(9), 2):
        t1, t2 = TEMPS[i], TEMPS[j]
        b = line(1 / LAM, np.log(N[t2] / N[t1]), np.hypot(REL[t1], REL[t2]))[0]
        ratio[j, i] = b / (1 / KELVIN[t1] - 1 / KELVIN[t2]) / C2
    print("  All pairs from the slope against 1/lambda, hc/k / accepted (rows T2, columns T1)")
    for j in range(1, 9):
        print(f"  {TEMPS[j]:6d}", " ".join(f"{v:6.3f}" for v in ratio[j, :j]))
    far = [ratio[j, i] for i, j in combinations(range(9), 2) if j - i >= 4]
    print(f"  pairs at least 200 C apart: {min(far):.3f} to {max(far):.3f}")
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#257de0", "#efefef", "#dc3c3d"])
    im = ax.imshow(ratio[1:, :-1], cmap=cmap, vmin=0.7, vmax=1.3)
    for j in range(1, 9):
        for i in range(j):
            ax.text(i, j - 1, f"{ratio[j, i]:.2f}", ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks(range(8), TEMPS[:-1])
    ax.set_yticks(range(8), TEMPS[1:])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Colder furnace temperature [°C]", ylabel="Hotter furnace temperature [°C]")
    fig.colorbar(im, label="hc/k divided by the accepted value", shrink=0.8)
    heading(fig, "Method 1a, all 36 pairs: hc/k from the slope, relative to accepted",
            "1.00 = accepted value. Neighbouring temperatures (diagonal) are the most sensitive to temperature errors.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "1a_3_hc_over_k_all_pairs.png")


# ---------------------------------------------------------------- 1b and 2b
def signal(t, w, band):
    """Net signal and relative error at one wavelength, or integrated over w +- HALF_BAND."""
    wl, net, _, _ = PREP[t]
    if not band:
        i = np.argmin(np.abs(GRID - w))
        return N[t][i], REL[t][i]
    m = np.abs(wl - w) <= HALF_BAND
    total = np.trapezoid(net[m], wl[m])
    g = np.abs(GRID - w) <= HALF_BAND
    independent = m.sum() / 5               # the instrument smooths over 5 pixels
    return total, np.nanmean(REL[t][g]) / np.sqrt(independent)


def two_colour(band):
    inv = np.array([1 / KELVIN[t] for t in TEMPS])
    out = {}
    for w in SHORT:
        d = 1e3 / w - 1e3 / LONG
        a, b = (np.array([signal(t, v, band) for t in TEMPS]) for v in (w, LONG))
        y = np.log(a[:, 0] / b[:, 0])
        s_noise = np.hypot(a[:, 1], b[:, 1])
        s = np.hypot(s_noise, C2 * d * inv ** 2 * FURNACE_READING)
        weighted = line(inv, y, s)
        # Equal weights: the scatter around the line is far larger than noise + 1 K (weighted chi2/dof >> 1),
        # so noise weights would only change which temperatures dominate. The error comes from the scatter.
        rough = line(inv, y, np.ones(9))
        slope, icpt, err, chi = line(inv, y, np.full(9, np.sqrt(rough[3])))
        i0 = TEMPS.index(REFERENCE)
        kelvin = 1 / (inv[i0] - (y - y[i0]) / (C2 * d))
        terr = kelvin ** 2 / (C2 * d) * np.hypot(s_noise, s_noise[i0])
        out[w] = dict(y=y, slope=slope, icpt=icpt, c2=-slope / d, err=err / d, weighted=-weighted[0] / d, chi=weighted[3], noise=s_noise,
                      T={t: (k - 273.15, e) for t, k, e in zip(TEMPS, kelvin, terr) if t != REFERENCE})
    return inv, out


def print_two_colour(name, out):
    print(f"\n{name}: ln ratio against 1/T, nine temperatures. hc/k and T (reference 1000 C)")
    for w, o in out.items():
        print(f"  {w}/{LONG} nm: hc/k {o['c2']:.0f} +- {o['err']:.0f}  /accepted {o['c2'] / C2:.3f}  (noise + 1 K weights: {o['weighted'] / C2:.3f}, chi2/dof {o['chi']:.1f})"
              f"  noise of ln ratio at 800 C {o['noise'][0]:.4f}, at 1000 C {o['noise'][4]:.4f}")
        print("     T - furnace:", " ".join(f"{t}:{v[0] - t:+.0f}+-{v[1]:.1f}" for t, v in o["T"].items()))


def plot_lines(ax, inv, out, what="wavelengths"):
    for (w, o), c in zip(out.items(), (BLUE, ORANGE, AQUA)):
        for i, t in enumerate(TEMPS):
            ax.plot(inv[i] * 1e3, o["y"][i], MARK[DATA[t]["ms"]], color=c, ms=8, mec="white")
        ax.plot(inv * 1e3, o["icpt"] + o["slope"] * inv, color=c, lw=2,
                label=f"{w} / {LONG} nm: hc/k = {o['c2']:.0f} ± {o['err']:.0f}")
    for i, t in enumerate(TEMPS):               # name the temperature of each point on the upper line
        ax.annotate(f"{t} °C", (inv[i] * 1e3, out[SHORT[-1]]["y"][i]), (4, 9), textcoords="offset points", fontsize=9,
                    color=INK)
    ax.set_xlabel("1 / T  [10$^{-3}$ K$^{-1}$],  T = furnace temperature in kelvin")
    ax.set_ylim(top=0.45)
    ax.set_xlim(right=0.955)
    ax.legend(fontsize=9.5, loc="lower left", title=f"{what}: hc/k from the slope [µm K]  (accepted: 14388)")


def method_1b():
    inv, out = two_colour(False)
    print_two_colour("1b", out)
    fig, ax = plt.subplots(figsize=(9, 6.4))
    plot_lines(ax, inv, out)
    ax.set_ylabel(f"ln of intensity ratio:  ln [ I(short λ) / I({LONG} nm) ]")
    heading(fig, "Intensity ratio of two wavelengths against 1/T: the slope of the line gives hc/k",
            "Planck predicts a straight line only against 1/T.\nCircles 87 ms, squares 18 ms, triangles 1 ms: no jump between them, because the unknown scale cancels.")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    save(fig, "1b_1_ln_ratio_vs_inverse_T.png")
    return out


def plot_1b_temperature(out, res3b):
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    furnace_plot(ax, [(f"1b, {w}/{LONG} nm", c, m, out[w]["T"])
                      for w, c, m in zip(SHORT, (BLUE, ORANGE, AQUA), "osD")]
                 + [("3b, all wavelengths", INK, "^", res3b[REFERENCE])])
    heading(fig, "Method 1b: temperature from two wavelengths (reference: 1000 °C)",
            "A consistency check of 3b, not an independent measurement. Bars: noise only.")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "1b_2_temperature_vs_furnace.png")


def method_2b(points):
    inv, out = two_colour(True)
    print_two_colour("2b (40 nm bands)", out)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.2), width_ratios=(1.35, 1))
    plot_lines(ax, inv, out, "band centres")
    ax.set_ylabel(f"ln of area ratio:  ln [ area(short band) / area({LONG - HALF_BAND}-{LONG + HALF_BAND} nm) ]")
    for k, (name, o, c, m) in enumerate((("1b, single points", points, BLUE, "o"), ("2b, 40 nm bands", out, ORANGE, "s"))):
        bx.errorbar(np.arange(3) + (k - .5) * .16, [o[w]["c2"] for w in SHORT], [o[w]["err"] for w in SHORT], color=c,
                    marker=m, ms=9, lw=0, elinewidth=1.8, capsize=4, mec="white", label=name)
    bx.axhline(C2, color=INK, lw=1.8, ls="--")
    bx.text(2.45, C2 + 15, "accepted 14388", ha="right", va="bottom", fontsize=9)
    bx.set_xticks(range(3), [f"{w} / {LONG} nm" for w in SHORT])
    bx.set(xlim=(-.5, 2.5), ylabel="hc/k [µm K]")
    bx.set_title("hc/k: single wavelengths compared with bands")
    bx.legend(fontsize=9.5)
    heading(fig, "Ratio of the areas under two bands of the spectrum against 1/T: the slope of the line gives hc/k",
            "Planck predicts a straight line only against 1/T. Bands are 40 nm wide, centred on the wavelengths of method 1b. Circles 87 ms, squares 18 ms, triangles 1 ms.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "2b_band_ratio.png")


# ---------------------------------------------------------------- 3a
def fit_planck(t, detector, limit=1000):
    r = curve(DETECTORS[detector])
    m = np.isfinite(N[t]) & (GRID <= limit)
    scale = np.nanmax(N[t]) / np.max(planck(LAM, 1273.15) * r)
    f = lambda lam, a, k: a * scale * np.interp(lam, LAM, r) * planck(lam, k)
    p, cov = curve_fit(f, LAM[m], N[t][m], p0=(1, 1273.15), sigma=REL[t][m] * N[t][m], absolute_sigma=True, maxfev=20000)
    chi = np.sum(((N[t][m] - f(LAM[m], *p)) / (REL[t][m] * N[t][m])) ** 2) / (m.sum() - 2)
    return dict(T=p[1] - 273.15, err=np.sqrt(cov[1, 1] * max(1, chi)), chi=chi, r=r, model=f(LAM, *p))


def method_3a():
    fits = {(d, t): fit_planck(t, d) for d in DETECTORS for t in TEMPS}
    print("\n3a. Least-squares fit of A*R*Planck(T): T [C], error, chi2/dof; last column: same fit up to 900 nm only")
    for d in DETECTORS:
        for t in TEMPS:
            o = fits[d, t]
            print(f"  {d:8s} {t}: {o['T']:7.0f} +- {o['err']:4.0f}  chi2/dof {o['chi']:8.0f}   {fit_planck(t, d, 900)['T']:7.0f}")

    for d in DETECTORS:
        fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), sharex=True)
        for ax, t in zip(axes.flat, TEMPS):
            o = fits[d, t]
            y, f = N[t] / o["r"], o["model"] / o["r"]
            ax.plot(GRID, y / np.nanmax(f), "o", color=BLUE, ms=5, mec="white", mew=.5,
                    label="measurement / detector sensitivity")
            ax.plot(GRID, f / np.nanmax(f), color=ORANGE, lw=2, label="best-fit Planck curve")
            ax.set_title(f"Furnace {t} °C, fitted T = {o['T']:.0f} ± {o['err']:.0f} °C")
            ax.set_ylim(0)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncols=2, fontsize=10.5)
        fig.supylabel("Intensity (fitted curve at 1000 nm = 1)", fontsize=11)
        fig.supxlabel("Wavelength λ [nm]", fontsize=11, y=.03)
        heading(fig, f"Planck curve fitted to each corrected spectrum (detector curve {d})",
                "Fitted parameters: temperature and overall height. 1200 °C: saturated wavelengths removed.")
        fig.tight_layout(rect=(0.005, 0.03, 1, 0.985))
        save(fig, f"3a_planck_fit_{d}.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, d in zip(axes, DETECTORS):
        ax.axhline(0, color=INK, lw=1.5)
        for t in TEMPS:
            ax.plot(GRID, 100 * (N[t] / fits[d, t]["model"] - 1), color=COLORS[t], lw=1.8, label=f"{t} °C")
        ax.set_title(f"Detector curve {d}")
        ax.set_xlabel("Wavelength λ [nm]")
    axes[0].set_ylabel("(measurement - fitted curve) / fitted curve [%]")
    axes[0].legend(title="Furnace", ncols=3, fontsize=9.5)
    heading(fig, "How far the measurement is from the fitted Planck curve",
            "Zero = perfect fit. The same pattern at every temperature is probably instrument response missing from the detector curve.")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "3a_fit_residuals.png")
    return {d: {t: (fits[d, t]["T"], fits[d, t]["err"]) for t in TEMPS} for d in DETECTORS}


def summary(res3b, res3a):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.4))
    series = [("3b (reference 1000 °C)", BLUE, "o", res3b[REFERENCE])] + [
        (f"3a, detector {d}", c, m, res3a[d]) for d, c, m in zip(DETECTORS, (ORANGE, AQUA), "sD")]
    ax.plot([780, 1220], [780, 1220], color=INK, lw=1.5, label="extracted = furnace (upper limit)")
    for name, c, m, res in series:
        ax.errorbar(list(res), [v[0] for v in res.values()], [v[1] for v in res.values()], color=c, marker=m, ms=8,
                    lw=0, elinewidth=1.5, capsize=3, mec="white", label=name)
    ax.set(xlabel="Furnace temperature [°C]", ylabel="Extracted temperature [°C]")
    ax.set_xticks(TEMPS)
    ax.legend(fontsize=9.5)
    furnace_plot(bx, series)
    bx.set_title("The same, as a difference from the furnace")
    heading(fig, "Method 3 summary: temperature from the radiation against the furnace temperature",
            "3b is relative to its reference. 3a needs no reference but depends on the detector curve. Bars: fit error only.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "3_summary_temperature.png")


# ---------------------------------------------------------------- 4
def method_4():
    print("\n4. Exponent n of S ~ T^n within one integration time (3 points each)")
    fine = np.linspace(.05, 400, 800000)
    bands = {87: (600, 1000), 18: (600, 1000), 1: (600, 700)}   # 1 ms: 1200 C is saturated above 700 nm
    out = {}
    for ms, ts in GROUPS.items():
        lo, hi = bands[ms]
        tk = np.array([KELVIN[t] for t in ts])
        for d, name in DETECTORS.items():
            s, frac, moving = [], [], []
            for t, k in zip(ts, tk):
                wl, net, _, _ = PREP[t]
                y = net / curve(name, wl)
                m = (wl >= lo) & (wl <= hi)
                s.append(np.trapezoid(y[m], wl[m]))
                lam = np.linspace(lo, hi, 2000) / 1e3
                frac.append(np.trapezoid(planck(lam, k), lam) / np.trapezoid(planck(fine, k), fine))
                g = np.linspace(lo * tk[-1] / k, hi * tk[0] / k, 2000)      # limits with lambda*T fixed
                moving.append(np.trapezoid(np.interp(g, wl, y), g))
            s, frac, moving = map(np.array, (s, frac, moving))
            n = lambda v: np.polyfit(np.log(tk), np.log(v), 1)[0]
            # error from 1 K in each reading, including the effect through F(T)
            lt = np.log(tk) - np.log(tk).mean()
            local = np.gradient(np.log(frac), np.log(tk))
            err = np.sqrt(np.sum((lt / np.sum(lt ** 2) * (n(s / frac) + local) / tk) ** 2)) * FURNACE_READING
            out[ms, d] = dict(tk=tk, s=s, total=s / frac, n=n(s), nt=n(s / frac), err=err)
            print(f"  {ms:3d} ms {lo}-{hi} nm {d:8s} S: {n(s):5.2f}  S/F: {n(s / frac):5.2f} +- {err:.2f}"
                  f"  moving band: {n(moving):5.2f}   F [%]:", " ".join(f"{100 * f:.3f}" for f in frac))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8), sharey=True)
    for ax, (ms, ts) in zip(axes, GROUPS.items()):
        o = out[ms, "ILX511"]
        x = o["tk"] / o["tk"][0]
        for v, n, c, m, name in ((o["s"], o["n"], BLUE, "o", "measured band"),
                                 (o["total"], o["nt"], ORANGE, "s", "completed to all wavelengths")):
            ax.loglog(o["tk"], v / v[0], m, color=c, ms=9, mec="white", label=f"{name}: $T^{{{n:.2f}}}$")
            fit = np.polyfit(np.log(x), np.log(v / v[0]), 1)
            ax.plot(o["tk"], np.exp(np.polyval(fit, np.log(x))), color=c, lw=2)
        ax.plot(o["tk"], x ** 4, color=INK, ls="--", lw=1.6, label="Stefan-Boltzmann: $T^4$")
        ax.set_title(f"{ms} ms, band {bands[ms][0]}-{bands[ms][1]} nm")
        ax.set_xticks(o["tk"], [f"{k:.0f}\n({t} °C)" for k, t in zip(o["tk"], ts)])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Furnace temperature [K]")
        ax.legend(fontsize=9.5, loc="upper left")
    ticks = [1, 1.5, 2, 3, 4]
    axes[0].set_yticks(ticks, [str(v) for v in ticks])
    axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_ylabel("Radiation relative to the coldest in the group")
    heading(fig, "Method 4: Stefan-Boltzmann, before and after completing the missing wavelengths",
            "The completion factor comes from Planck, so this is a consistency check, not independent evidence. Detector curve ILX511; log-log axes.")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "4_stefan_boltzmann.png")


if __name__ == "__main__":
    print("Noise of one sample [%] at 600, 700, 800, 900, 1000 nm")
    for _t in TEMPS:
        print(f"  {_t}:", " ".join(f"{100 * v:6.2f}" for v in REL[_t][::10]))
    r3b = method_3b()
    method_1a()
    r1b = method_1b()
    plot_1b_temperature(r1b, r3b)
    method_2b(r1b)
    r3a = method_3a()
    summary(r3b, r3a)
    method_4()
