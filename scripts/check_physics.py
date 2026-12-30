"""Numerical check of every equation and number quoted in docs/physics.md. Uses no measured data."""
import numpy as np
from scipy import constants as C
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

h, c, k = C.h, C.c, C.k
C2 = h * c / k                                   # [m K]
T0 = 273.15


def B_nu(nu, T):
    return 2 * h * nu ** 3 / c ** 2 / np.expm1(h * nu / (k * T))


def B_lam(lam, T):
    return 2 * h * c ** 2 / lam ** 5 / np.expm1(C2 / (lam * T))


def wien(lam, T):
    return 2 * h * c ** 2 / lam ** 5 * np.exp(-C2 / (lam * T))


def check(name, got, want, tol=1e-6):
    ok = abs(got / want - 1) < tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got:.7g} vs {want:.7g}")
    assert ok, name


def integral(lo, hi, T):
    """Integral of B_lam over wavelength, done in x = c2/(lam T)."""
    f = lambda x: x ** 3 / np.expm1(x)
    x_hi = C2 / (lo * T) if lo else 200
    return 2 * k ** 4 * T ** 4 / (h ** 3 * c ** 2) * quad(f, C2 / (hi * T) if np.isfinite(hi) else 0, x_hi)[0]


T, lam = 1273.15, 700e-9
nu = c / lam
sigma = 2 * np.pi ** 5 * k ** 4 / (15 * h ** 3 * c ** 2)
a = 8 * np.pi ** 5 * k ** 4 / (15 * h ** 3 * c ** 3)
x_lam = brentq(lambda x: x - 5 * (1 - np.exp(-x)), 1, 10)
x_nu = brentq(lambda x: x - 3 * (1 - np.exp(-x)), 1, 10)
print("Constants")
check("c2 = hc/k", C2, C.physical_constants["second radiation constant"][0])
check("2hc^2", 2 * h * c ** 2, C.physical_constants["first radiation constant for spectral radiance"][0])
check("sigma", sigma, C.sigma)
check("sigma = a c / 4", a * c / 4, sigma)
check("b = c2/x", C2 / x_lam, C.Wien)
check("b_nu = x k/h", x_nu * k / h, C.physical_constants["Wien frequency displacement law constant"][0])
print(f"     a = {a:.6e} J m^-3 K^-4, x_lam = {x_lam:.4f}, x_nu = {x_nu:.4f}")

print("Planck forms")
u_nu = 8 * np.pi * h * nu ** 3 / c ** 3 / np.expm1(h * nu / (k * T))
u_lam = 8 * np.pi * h * c / lam ** 5 / np.expm1(C2 / (lam * T))
check("B_nu = c u_nu / 4pi", c * u_nu / (4 * np.pi), B_nu(nu, T))
check("B_lam = c u_lam / 4pi", c * u_lam / (4 * np.pi), B_lam(lam, T))
check("B_lam = B_nu c/lam^2", B_nu(nu, T) * c / lam ** 2, B_lam(lam, T))
check("pi * integral B_lam = sigma T^4", np.pi * integral(0, np.inf, T), sigma * T ** 4)
peak = minimize_scalar(lambda l: -B_lam(l, T), bounds=(1e-6, 5e-6), method="bounded", options={"xatol": 1e-12}).x
check("peak of B_lam", peak * T, C.Wien, 1e-4)
check("Wien error = exp(-x)", 1 - wien(lam, T) / B_lam(lam, T), np.exp(-C2 / lam / T), 1e-5)

for lo, factor in ((5e-6, 7.8), (0.7e-6, 1 / 100)):     # halving the wavelength at 1000 C
    drop = np.expm1(C2 / (lo * T)) / np.expm1(C2 / (2 * lo * T))
    check(f"{2e6 * lo:.1f} -> {1e6 * lo:.1f} um: x32, occupation /{drop:.1f}",
          B_lam(lo, T) / B_lam(2 * lo, T), factor, 0.01)
print(f"     photon at 700 nm {h * c / lam / C.e:.2f} eV, k_B T at 1000 C {k * T / C.e:.2f} eV, x = {C2 / lam / T:.1f}, "
      f"e^x = {np.exp(C2 / lam / T):.2g}")
print("Relations used in the analysis")
d = 1e-3
dlnB = (np.log(B_lam(lam, T + d)) - np.log(B_lam(lam, T - d))) / (2 * d)
x = C2 / (lam * T)
check("dlnB/dT = c2/(lam T^2) / (1-e^-x)", dlnB, x / T / (1 - np.exp(-x)))
T1, T2, l1, l2 = 1373.15, 1273.15, 650e-9, 850e-9
r = np.log(wien(lam, T1) / wien(lam, T2))
check("ln ratio at fixed wavelength", r, -C2 / lam * (1 / T1 - 1 / T2))
check("T from reference", 1 / (1 / T2 - lam / C2 * r), T1)
y1, y2 = (np.log(l ** 5 * wien(l, T)) for l in (l1, l2))
check("spectrum shape slope = -c2/T", (y1 - y2) / (1 / l1 - 1 / l2), -C2 / T)
q = wien(l1, T) / wien(l2, T)
check("two-colour T", C2 * (1 / l2 - 1 / l1) / (np.log(q) + 5 * np.log(l1 / l2)), T)
eps = 0.4
TL = 1 / (1 / T - lam / C2 * np.log(eps))
check("radiance temperature", wien(lam, TL), eps * wien(lam, T))
print(f"     eps=0.4, 700 nm, 1000 C: radiance temperature {TL - T:.1f} K from the true one")
f, B = 0.05, 1.0
check("cavity with cold opening", eps * B + (1 - eps) * (1 - f) * B, (1 - (1 - eps) * f) * B)
grid = np.linspace(1073.15, 1323.15, 6)
for name, true in (("uniform -10 K", grid - 10), ("lag growing 0 to 10 K", grid - np.linspace(0, 10, 6))):
    fitted = -np.polyfit(1 / grid, -C2 / lam / true, 1)[0] * lam / C2
    off = true - grid
    check(f"hc/k bias, {name}", fitted,
          1 - 2 * off.mean() / grid.mean() + (off[-1] - off[0]) / np.ptp(grid), 3e-3)

print("\nTable per temperature")
print("  C     K    peak um  sigmaT^4 kW/m2  Wien err 1000nm %  600-1000nm part of total %")
for t in range(800, 1201, 100):
    K = t + T0
    print(f"{t:5d} {K:8.2f} {C.Wien / K * 1e6:6.2f} {sigma * K ** 4 / 1e3:8.1f} "
          f"{100 * np.exp(-C2 / 1e-6 / K):12.5f} {100 * np.pi * integral(600e-9, 1000e-9, K) / (sigma * K ** 4):12.3f}")
print("Table per wavelength: c2/lam [K], exponent n at 800/1000/1200 C, dI/I % per 1 K at 1000 C, "
      "dT [K] per 10% in I at 1000 C, growth 800->1050 C")
for w in (600, 700, 850, 1000):
    s = C2 / (w * 1e-9)
    n = [s / (t + T0) for t in (800, 1000, 1200)]
    print(f"{w:5d} {s:8.0f} " + " ".join(f"{v:5.1f}" for v in n) +
          f" {100 * s / T ** 2:6.2f} {0.1 * T ** 2 / s:6.1f} {B_lam(w * 1e-9, 1323.15) / B_lam(w * 1e-9, 1073.15):6.1f}")
band = lambda K: integral(600e-9, 1000e-9, K)
print("effective exponent of the 600-1000 nm integral at 1000 C:",
      round(np.log(band(T + 1) / band(T - 1)) / np.log((T + 1) / (T - 1)), 1))
