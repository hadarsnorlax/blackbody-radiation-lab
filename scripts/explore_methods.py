"""Feasibility check of the three agreed analysis methods and the T^4 relation. Prints numbers only.

Furnace temperatures are used as if they were the tungsten temperature; they are really an upper limit.
Nothing here is fed back into the data. Detector curves come from the Sony datasheets.
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C2 = 14387.77                       # hc/k_B [um K]
TEMPS = list(range(800, 1201, 50))  # furnace [C]
KELVIN = np.array(TEMPS) + 273.15
GROUPS = {"87 ms": [800, 850, 900], "18 ms": [950, 1000, 1050], "1 ms": [1100, 1150, 1200]}
WAVE = np.arange(500, 1050.5, 0.5)  # [nm], the native sampling


def load(temp):
    path = ROOT / "data" / "raw" / f"{temp}C.SSM"
    with open(path) as f:
        f.readline()
        ms = int(re.search(r"Time:\s*(\d+)ms", f.readline())[1])
    wl, raw = np.loadtxt(path, skiprows=2)[:-1].T
    bg = raw[(wl >= 350) & (wl < 430)].mean()
    raw = np.where(raw >= 60000, np.nan, raw)
    return np.interp(WAVE, wl, raw), bg, ms


DATA = {t: load(t) for t in TEMPS}


def curve(name):
    wl, r = np.loadtxt(ROOT / "data" / "reference" / name, delimiter=",", skiprows=1).T
    r = np.interp(WAVE, wl, r)
    return r / r[WAVE == 700]


DET = {"ILX511": curve("sony_ilx511_sensitivity.csv"), "ILX511B": curve("sony_ilx511b_sensitivity.csv")}


def net(t, offset=0.0, subtract=True):
    raw, bg, _ = DATA[t]
    return raw - (bg + offset if subtract else 0)


def planck(kelvin, wave=WAVE):
    lam = wave / 1e3
    return lam ** -5 / (np.exp(C2 / (lam * kelvin)) - 1)


def at(y, w):
    return y[np.abs(WAVE - w) <= 3].mean()


def between(lo, hi):
    return (WAVE >= lo) & (WAVE <= hi)


def fmt(values, digits=3):
    return " ".join(f"{v:8.{digits}f}" for v in values)


def slope(x, y):
    ok = np.isfinite(y)
    return np.polyfit(np.asarray(x)[ok], np.asarray(y)[ok], 1)[0]


def two_colour(w1, w2, temps=TEMPS, **kw):
    """hc/k_B (relative) from ln[I(w1)/I(w2)] against 1/T. Time, geometry and detector cancel."""
    y = np.array([np.log(at(net(t, **kw), w1) / at(net(t, **kw), w2)) for t in temps])
    return -slope(1 / (np.array(temps) + 273.15), y) / (C2 * (1e3 / w1 - 1e3 / w2))


print("0. BACKGROUND: difference of other windows from the 350-430 nm mean, and net counts at 600, 700, 1000 nm")
for t in TEMPS:
    wl, raw = np.loadtxt(ROOT / "data" / "raw" / f"{t}C.SSM", skiprows=2)[:-1].T
    d = [raw[(wl >= lo) & (wl < hi)].mean() - DATA[t][1] for lo, hi in ((345, 380), (400, 450))]
    print(f"  {t}: 345-380 {d[0]:+6.1f}  400-450 {d[1]:+6.1f}  net", fmt([at(net(t), w) for w in (600, 700, 1000)], 0))

PAIRS = [(600, 700), (600, 850), (650, 850), (650, 1000), (700, 1000), (600, 1000)]
print("1. TWO-COLOUR RATIO: hc/k_B relative to accepted")
for p in PAIRS:
    print(f"  {p}: all {two_colour(*p):.3f}  800-1050 {two_colour(*p, TEMPS[:6]):.3f}"
          f"  offset +50 {two_colour(*p, offset=50):.3f}  -50 {two_colour(*p, offset=-50):.3f}"
          f"  no subtraction {two_colour(*p, subtract=False):.3f}")

print("\n1b. ONE WAVELENGTH, same integration time: measured ratio / Planck ratio")
for g, ts in GROUPS.items():
    for a, b in zip(ts, ts[1:]):
        r = [at(net(b), w) / at(net(a), w) / (planck(b + 273.15, w) / planck(a + 273.15, w))
             for w in (600, 650, 700, 850, 1000)]
        print(f"  {b}/{a}:", fmt(r))

print("\n2. BAND INTEGRALS")
BANDS = [(600, 700), (960, 1000), (600, 1000)]
for lo, hi in BANDS:
    m = between(lo, hi)
    print(f"  {lo}-{hi} nm: measured ratio, then Planck ratio without R / with ILX511 / with ILX511B")
    for ts in GROUPS.values():
        for a, b in zip(ts, ts[1:]):
            meas = net(b)[m].sum() / net(a)[m].sum()
            pl = [(planck(b + 273.15) * r)[m].sum() / (planck(a + 273.15) * r)[m].sum() for r in (1, *DET.values())]
            print(f"    {b}/{a}:", fmt([meas, *pl]))
print("  Q = band(600-700)/band(960-1000) of one spectrum; Q(T)/Q(800): measured, Planck without R, ILX511, ILX511B")
a, b = between(600, 700), between(960, 1000)
q = lambda y: y[a].sum() / y[b].sum()
rows = [np.array([q(net(t)) for t in TEMPS])] + [np.array([q(planck(k) * r) for k in KELVIN]) for r in (1, *DET.values())]
for t, *v in zip(TEMPS, *[r / r[0] for r in rows]):
    print(f"    {t}:", fmt(v))

print("\n3. SHAPE FIT of A*Planck(T) after dividing by R: ln(I lambda^5 / R) against 1/lambda, T in C")


def shape_temperature(t, r, window, **kw):
    lam = WAVE / 1e3
    y = net(t, **kw)
    m = between(*window) & (y > 200)
    s = slope(1 / lam[m], np.log(y[m] * lam[m] ** 5 / r[m]))
    return -C2 / s - 273.15


print("   (1200 C has a saturated gap, so its fit uses different wavelengths and is not comparable)")
print("   furnace                 ", fmt(TEMPS, 0))
for window in ((600, 900), (600, 1000), (600, 710), (550, 900)):
    for name, r in {"no R": np.ones_like(WAVE), **DET}.items():
        print(f"   {window} {name:9s}", fmt([shape_temperature(t, r, window) for t in TEMPS], 0))
for off in (-50, 50):
    print(f"   (600, 900) ILX511 offset {off:+d}", fmt([shape_temperature(t, DET["ILX511"], (600, 900), offset=off) for t in TEMPS], 0))

print("\n3b. 1/T difference to 1000 C from the ratio of two spectra (no R, no time): T in C if 1000 C is exact")
lam = WAVE / 1e3
m0 = between(600, 1000)
out = []
for t in TEMPS:
    y = np.log(np.clip(net(t), 1, None) / net(1000))
    out.append(1 / (1 / 1273.15 - slope(1 / lam[m0], y[m0]) / C2) - 273.15)
print("   ", fmt(out, 0))
# Highest 1000 C anchor for which no temperature exceeds its furnace reading
inv = 1 / (np.array(out) + 273.15) - 1 / 1273.15
shift = max(1 / KELVIN - inv)
print(f"    furnace as upper limit at every T: tungsten at the 1000 C setting <= {1 / shift - 273.15:.0f} C; all T:")
print("   ", fmt(1 / (shift + inv) - 273.15, 0))

print("\n4. T^4. Exponent n of integral ~ T^n")
lt = np.log(KELVIN)
print("  fixed band 600-1000 nm, Planck, all T:", round(slope(lt, [np.log(planck(k)[m0].sum()) for k in KELVIN]), 2))
lo, hi = 600 * KELVIN[-1], 1000 * KELVIN[0]      # band limits move as lambda*T = const
print(f"  moving band, lambda*T = {lo / 1e3:.0f}-{hi / 1e3:.0f} um K")


def moving(y, k):
    w = np.linspace(lo / k, hi / k, 400)
    return np.interp(w, WAVE, y).mean() * (hi - lo) / k


print("  Planck, all T:", round(slope(lt, [np.log(moving(planck(k), k)) for k in KELVIN]), 3))
for name, r in {"no R": np.ones_like(WAVE), **DET}.items():
    y = np.array([np.log(moving(net(t) / r / DATA[t][2], k)) for t, k in zip(TEMPS, KELVIN)])
    res = [round(float(slope(lt[i:j], y[i:j])), 2) for i, j in ((0, 6), (0, 3), (3, 6), (6, 9))]
    print(f"  measured {name:8s} 800-1050, 87 ms, 18 ms, 1 ms:", res)

print("\n5. WORKED EXAMPLES (early feasibility check, old method names; final analysis: scripts/analysis.py)")
H_OVER_C2 = 1.380649e-23 / 2.99792458e8 * 1e-6      # h = kB c2 / c, with c2 in um K
w1, w2 = 650, 1000
d = 1e3 / w1 - 1e3 / w2
y = np.array([np.log(at(net(t), w1) / at(net(t), w2)) for t in TEMPS])
m1 = slope(1 / KELVIN, y)
print(f"  1a {w1}/{w2}: y =", fmt(y), f"\n     slope {m1:.0f} K, expected {-C2 * d:.0f} K, c2 {-m1 / d:.0f} um K, h {-m1 / d * H_OVER_C2:.3e} J s")
i1, i2 = at(net(950), 700), at(net(1000), 700)
arg = 1 / 1223.15 - 1 / 1273.15
print(f"  1b 700 nm: net {i1:.0f} -> {i2:.0f}, ratio {i2 / i1:.3f}, Planck {np.exp(C2 / .7 * arg):.3f}, c2 {np.log(i2 / i1) * .7 / arg:.0f}")
ts = [950, 1000, 1050]
m3 = slope(1 / (np.array(ts) + 273.15), [np.log(at(net(t), 700)) for t in ts])
print(f"  1c 700 nm, 18 ms: slope {m3:.0f} K, expected {-C2 / .7:.0f} K, c2 {-m3 * .7:.0f}")
qm, qt = (q(net(1000)) / q(net(800)), q(planck(1273.15) * DET['ILX511']) / q(planck(1073.15) * DET['ILX511']))
print(f"  2a Q(800) {q(net(800)):.4f}, Q(1000) {q(net(1000)):.4f}, ratio {qm:.3f}, theory {qt:.3f}")
grid = np.arange(900, 1700, 0.5)
qq = np.array([q(planck(k) * DET['ILX511']) for k in grid]) / q(planck(1273.15) * DET['ILX511'])
print("  2c T [C] from Q, 1000 C as reference, ILX511:", fmt([np.interp(q(net(t)) / q(net(1000)), qq, grid) - 273.15 for t in TEMPS], 0))
m4 = between(600, 900)
s4 = slope(1 / lam[m4], np.log(net(1000)[m4] * lam[m4] ** 5 / DET['ILX511'][m4]))
print(f"  3b 1000 C, ILX511, 600-900: slope {s4:.2f} um, T {-C2 / s4:.0f} K = {-C2 / s4 - 273.15:.0f} C")
s5 = slope(1 / lam[m4], np.log(net(1000)[m4] * lam[m4] ** 4 / DET['ILX511'][m4]))
print(f"     same if the curve were per photon (extra factor lambda): {-C2 / s5 - 273.15:.0f} C")


def curve_fit_temperature(t, r):
    """Least squares of A*R*B(T) to the net counts; for each T the best A is analytic."""
    y, best = net(t)[m4], []
    for k in grid:
        f = (r * planck(k))[m4]
        best.append(((y - (y @ f) / (f @ f) * f) ** 2).sum())
    return grid[int(np.argmin(best))] - 273.15


for name, r in DET.items():
    print(f"  3a {name} 600-900, T [C], without 1200:", fmt([curve_fit_temperature(t, r) for t in TEMPS[:-1]], 0))
s6 = slope(1 / lam[m0], np.log(net(1050) / net(1000))[m0])
print(f"  3c 1050/1000: slope {s6:.4f} um, 1/T {1 / 1273.15 - s6 / C2:.4e}, T {1 / (1 / 1273.15 - s6 / C2) - 273.15:.0f} C")
print("  4a limits [nm]:", {t: (round(lo / k), round(hi / k)) for t, k in zip(TEMPS, KELVIN)})
n = slope(np.log(np.array(ts) + 273.15), [np.log(at(net(t), 700)) for t in ts])
print(f"  4b 700 nm, 18 ms: n {n:.1f}, expected {C2 / .7 / 1273.15:.1f}")
