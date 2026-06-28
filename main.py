"""
Graphwar Trajectory Function
=============================
F8:  拖动设定坐标纸 (左上→右下)
F10: 点击模式 (样条拟合) — 点击关键点, 再按F10结束
F11: 点击模式 (线段连接) — 直线段连接所有点
ESC: 退出

输出单个连续函数表达式 (Graphwar兼容), 自动复制到剪贴板.
原点(0,0) = 第一个点击的点, y↑向上.
坐标纸范围: (-25,15) → (25,-15)
"""

import ctypes
import logging
import math
import threading
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
import keyboard
import pyperclip
from pynput import mouse
import tkinter as tk

# DPI awareness
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

# Logging
logging.basicConfig(
    filename="debug.log", filemode="w", level=logging.DEBUG,
    format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Config
GRID_X_MIN, GRID_Y_MAX = -25, 15
GRID_X_MAX, GRID_Y_MIN = 25, -15

# State
calibrated = False
cal_tl = None       # screen top-left
cal_br = None       # screen bottom-right
calibrating = False
cal_drag = None
clicking = False
trace_recording = False   # F7 mode
trace_points = []
click_points = []   # screen (x,y) list
_listener = None


# ─── Coord ───────────────────────────────────────────────────────────────────

def screen_to_grid(sx, sy):
    tx = (sx - cal_tl[0]) / (cal_br[0] - cal_tl[0])
    ty = (sy - cal_tl[1]) / (cal_br[1] - cal_tl[1])
    return (GRID_X_MIN + tx * (GRID_X_MAX - GRID_X_MIN),
            GRID_Y_MAX + ty * (GRID_Y_MIN - GRID_Y_MAX))

def grid_to_screen(gx, gy):
    tx = (gx - GRID_X_MIN) / (GRID_X_MAX - GRID_X_MIN)
    ty = (gy - GRID_Y_MAX) / (GRID_Y_MIN - GRID_Y_MAX)
    return (int(cal_tl[0] + tx * (cal_br[0] - cal_tl[0])),
            int(cal_tl[1] + ty * (cal_br[1] - cal_tl[1])))


# ─── Mouse ───────────────────────────────────────────────────────────────────

def on_move(x, y):
    if trace_recording:
        trace_points.append((x, y))

def on_click(x, y, button, pressed):
    global calibrating, cal_drag, cal_tl, cal_br, calibrated
    if button != mouse.Button.left:
        return
    if calibrating:
        if pressed:
            cal_drag = (x, y)
        else:
            cal_tl = cal_drag
            cal_br = (x, y)
            calibrated = True
            calibrating = False
            log.info("F8 calibrated TL=%s BR=%s", cal_tl, cal_br)
            print("[✓] 坐标纸已设定")
        return
    if clicking and pressed:
        click_points.append((x, y))
        gx, gy = screen_to_grid(x, y)
        n = len(click_points)
        log.info("Click #%d screen=(%d,%d) grid=(%.2f,%.2f)", n, x, y, gx, gy)
        print("  点 #%d: (%.1f, %.1f)" % (n, gx, gy))

def start_listener():
    global _listener
    _listener = mouse.Listener(on_move=on_move, on_click=on_click)
    _listener.start()

def stop_listener():
    global _listener
    if _listener:
        _listener.stop()
        _listener = None


# ─── Expression Formatting ───────────────────────────────────────────────────

def _f(n):
    """Format number to look human-written: integers when possible,
    short decimals otherwise, never scientific notation."""
    if abs(n) < 1e-10:
        return "0"
    # try rounding to nearby "clean" integers
    r = round(n)
    if abs(n - r) < 1e-3 * max(1.0, abs(n)):
        return str(int(r))
    # try snapping to half-integers (0.5 step)
    r5 = round(n * 2) / 2
    if abs(n - r5) < 5e-3 * max(1.0, abs(n)):
        return str(r5)
    # try 1 decimal place
    r1 = round(n, 1)
    if abs(n - r1) < 1e-2 * max(1.0, abs(n)):
        return str(r1)
    # otherwise show up to 3 significant decimals, no scientific notation
    s = f"{n:.3f}".rstrip('0').rstrip('.')
    return s

def _xshift(x0, power=1):
    """Build (x-h)^p, handling negative h: (x+5) not (x--5)."""
    if abs(x0) < 1e-12:
        return "x" if power == 1 else f"x^{power}"
    base = f"(x+{_f(abs(x0))})" if x0 < 0 else f"(x-{_f(x0)})"
    return base if power == 1 else f"{base}^{power}"

def _term(coeff, var, first=False):
    """Format one term: '3x^2' or '-x' (no multiplication sign before x).
    Skips terms whose formatted coefficient would render as '0' or '0.0'."""
    if abs(coeff) < 1e-9:
        return ""
    # also skip if _f would display the coefficient as "0" or "0.0"
    fc = _f(abs(coeff))
    if fc == "0" or fc == "0.0":
        return ""
    sign = "-" if coeff < 0 else ("" if first else "+ ")
    a = abs(coeff)
    sa = fc if abs(a - 1) > 1e-9 or not var else ""
    if var:
        return f"{sign}{sa}{var}" if sa else f"{sign}{var}"
    return f"{sign}{sa}"

def build_poly_expr(coeffs, x0=0):
    """Build polynomial expression string centered at x0."""
    degree = len(coeffs) - 1
    parts = []
    for i, c in enumerate(coeffs):
        power = degree - i
        # skip near-zero coeffs and those that _f would display as 0/0.0
        if abs(c) < 0.01:
            continue
        fc = _f(abs(c))
        if fc == "0" or fc == "0.0":
            continue
        if x0 == 0:
            var = "" if power == 0 else ("x" if power == 1 else f"x^{power}")
        else:
            var = "" if power == 0 else _xshift(x0, power)
        parts.append(_term(c, var, len(parts) == 0))
    return " ".join(parts) if parts else "0"


# ─── Fitting: Single Expression Through Origin ───────────────────────────────

def fit_single_expr(pts):
    """
    Fit y=f(x) in ABSOLUTE grid coords.
    Returns list of (score, mse, name, expr, func) sorted by score.
    """
    sorted_pts = sorted(pts, key=lambda p: p[0])
    xs = np.array([p[0] for p in sorted_pts])
    ys = np.array([p[1] for p in sorted_pts])
    n = len(sorted_pts)

    log.info("fit_single: %d pts", n)
    for i in range(n):
        log.info("  pt[%d] = (%.4f, %.4f)", i, xs[i], ys[i])

    if n < 2:
        return [(0, 0, "const", "0", lambda x: 0)]

    if n == 2:
        x0, y0 = xs[0], ys[0]
        x1, y1 = xs[1], ys[1]
        dx = x1 - x0
        if abs(dx) < 1e-9:
            return [(0, 0, "const", _f(y0), lambda x: y0)]
        a = (y1 - y0) / dx
        b = y0 - a * x0
        parts = [_term(a, "x", True)]
        if abs(b) > 1e-9: parts.append(_term(b, ""))
        return [(1, 0, "linear", " ".join(parts), lambda x, _a=a, _b=b: _a*x+_b)]

    candidates = []
    def mse(func):
        try:
            return float(np.mean([(func(xs[i]) - ys[i])**2 for i in range(n)]))
        except:
            return 1e18

    # ── Parameter snapping: round fitted params to "human" values ──
    # so we emit 2 / 6.8 / 25 instead of 0.000001 or 1.999973.
    def _snap_val(v):
        """Return a cleaner version of v if one is very close, else v."""
        av = abs(v)
        # try integer
        r = round(v)
        if abs(v - r) < 1e-3 * max(1.0, av):
            return float(r)
        # try 1 decimal
        r1 = round(v, 1)
        if abs(v - r1) < 5e-3 * max(1.0, av):
            return float(r1)
        # try simple fraction (0.5 step)
        r5 = round(v * 2) / 2
        if abs(v - r5) < 1e-2 * max(1.0, av):
            return float(r5)
        return v

    def _snap_params(popt, fit_func, base_mse, tol=0.02):
        """Greedily snap each param to a cleaner value if MSE stays within
        tol (relative) of base_mse. Returns possibly-cleaned popt."""
        popt = list(popt)
        for i in range(len(popt)):
            cand = _snap_val(popt[i])
            if cand == popt[i]:
                continue
            trial = list(popt)
            trial[i] = cand
            try:
                trial_mse = float(np.mean(
                    [(fit_func(xs[j], *trial) - ys[j])**2 for j in range(n)]))
            except Exception:
                continue
            ref = base_mse if base_mse > 1e-12 else 1e-6
            if trial_mse <= base_mse + tol * ref or trial_mse < 1e-9:
                popt = trial
        return popt

    # ═══ BOUNDARY CHECK ═══
    # If a candidate function goes outside the F8 grid box within the
    # [x_start, x_end] range of the clicked points, it's unusable in-game.
    x_lo, x_hi = float(xs[0]), float(xs[-1])
    grid_y_lo = min(GRID_Y_MIN, GRID_Y_MAX)
    grid_y_hi = max(GRID_Y_MIN, GRID_Y_MAX)

    def out_of_bounds(func):
        """True if f(x) exits the F8 box anywhere in [x_lo, x_hi]."""
        try:
            t = np.linspace(x_lo, x_hi, 200)
            vals = func(t)
            if not np.all(np.isfinite(vals)):
                return True
            margin = 0.5  # small tolerance
            return bool(np.min(vals) < grid_y_lo - margin or
                        np.max(vals) > grid_y_hi + margin)
        except Exception:
            return True

    # ═══ POLYNOMIALS ═══
    for deg in range(1, min(8, n)):
        V = np.column_stack([xs**k for k in range(deg, -1, -1)])
        try:
            c, _, _, _ = np.linalg.lstsq(V, ys, rcond=None)
            # Round coeffs to display precision and zero out tiny terms
            # so that func and expr use EXACTLY the same numbers
            c_list = list(c)
            c_clean = []
            for i, ci in enumerate(c_list):
                fc = _f(abs(ci))
                if fc in ("0", "0.0") or abs(ci) < 0.01:
                    c_clean.append(0.0)
                else:
                    # Use the _f-rounded value so func matches expr exactly
                    c_clean.append(float(fc) * (1 if ci >= 0 else -1))
            func = lambda x, _c=c_clean: sum(_c[i]*x**(len(_c)-1-i) for i in range(len(_c)))
            m = mse(func)
            candidates.append((deg, m, f"poly{deg}", build_poly_expr(c_clean), func))
        except: pass

    # ═══ SPECIAL FAMILIES (step / peak / ramp / sin) ═══
    # These are very easy to fit precisely — often better than trig.
    from scipy.optimize import curve_fit

    def _try_fit(fit_func, expr_func, name, cpx, p0=None, bounds=None):
        try:
            popt, _ = curve_fit(fit_func, xs, ys, p0=p0, bounds=bounds, maxfev=4000)
            func0 = lambda x, _p=popt, _f=fit_func: _f(x, *_p)
            base_mse = mse(func0)
            # snap params to human-friendly numbers if MSE barely changes
            popt = tuple(_snap_params(popt, fit_func, base_mse))
            func = lambda x, _p=popt, _f=fit_func: _f(x, *_p)
            m = mse(func)
            expr = expr_func(*popt).strip()
            candidates.append((cpx, m, name, expr, func))
        except Exception as e:
            log.info("  fit %s failed: %s", name, e)

    # helper: render  (x ± c)  consistently with the fit function's (x + c)
    def _xc(c):
        """'x-3', 'x+3', or 'x' matching numeric (x+c)."""
        if abs(c) < 1e-9:
            return "x"
        return f"x-{_f(abs(c))}" if c < 0 else f"x+{_f(c)}"

    # 1. Step (sigmoid):  k / (1 + exp(-a*(x+c)))   — high priority
    _try_fit(
        lambda x, k, a, c: k / (1 + np.exp(-a * (x + c))),
        lambda k, a, c: f"{_f(k)}/(1+exp(-{_f(a)}({_xc(c)})))",
        "step", 1,
        p0=[ys[-1]-ys[0], 1.0, -float(xs[len(xs)//2])],
        bounds=([-50, 0.01, -50], [50, 5.0, 50]),
    )

    # 2. Peak (Lorentzian):  k / (1 + (a*(x+c))^2)
    _try_fit(
        lambda x, k, a, c: k / (1 + (a * (x + c))**2),
        lambda k, a, c: f"{_f(k)}/(1+({_f(a)}({_xc(c)}))^2)",
        "peak", 2,
        p0=[float(np.max(ys)) - float(np.min(ys)), 1.0, -float(xs[np.argmax(ys)])],
        bounds=([-50, 0.01, -50], [50, 10.0, 50]),
    )

    # 3. Ramp step:  a * (abs(x+b) - abs(x+c))
    try:
        _try_fit(
            lambda x, a, b, c: a * (np.abs(x + b) - np.abs(x + c)),
            lambda a, b, c: f"{_f(a)}(abs({_xc(b)})-abs({_xc(c)}))",
            "ramp", 2,
            p0=[1.0, -float(xs[0]), -float(xs[-1])],
        )
    except Exception:
        pass

    # 4. sin(k*x)  — pure sine with optional vertical offset
    if n >= 3:
        for k_try in np.linspace(0.05, 2.0, 30):
            _try_fit(
                lambda x, A, k, d: A * np.sin(k * x) + d,
                lambda A, k, d: (f"{_f(A)}sin({_f(k)}x)"
                                 + (f" {'+' if d>=0 else '-'} {_f(abs(d))}" if abs(d)>1e-9 else "")),
                "sin", 4,
                p0=[1.0, k_try, 0.0],
                bounds=([-50, 0.01, -50], [50, 3.0, 50]),
            )

    # 5. Combinations of the above
    # 5a. step + linear:  k/(1+exp(-a(x+c))) + m*x + d   — high priority
    _try_fit(
        lambda x, k, a, c, m, d: k / (1 + np.exp(-a * (x + c))) + m * x + d,
        lambda k, a, c, m, d: (f"{_f(k)}/(1+exp(-{_f(a)}({_xc(c)})))"
                               + (" " + _term(m, "x") if abs(m)>1e-9 else "")
                               + (" " + _term(d, "") if abs(d)>1e-9 else "")),
        "step+lin", 2,
        p0=[ys[-1]-ys[0], 1.0, -float(xs[len(xs)//2]), 0.0, float(ys[0])],
        bounds=([-50, 0.01, -50, -50, -50], [50, 5.0, 50, 50, 50]),
    )

    # 5b. peak + linear:  k/(1+(a(x+c))^2) + m*x + d
    _try_fit(
        lambda x, k, a, c, m, d: k / (1 + (a * (x + c))**2) + m * x + d,
        lambda k, a, c, m, d: (f"{_f(k)}/(1+({_f(a)}({_xc(c)}))^2)"
                               + (" " + _term(m, "x") if abs(m)>1e-9 else "")
                               + (" " + _term(d, "") if abs(d)>1e-9 else "")),
        "peak+lin", 3,
        p0=[float(np.max(ys))-float(np.min(ys)), 1.0, -float(xs[np.argmax(ys)]), 0.0, float(ys[0])],
        bounds=([-50, 0.01, -50, -50, -50], [50, 10.0, 50, 50, 50]),
    )

    # 5c. two peaks:  k1/(1+(a1(x+c1))^2) + k2/(1+(a2(x+c2))^2)
    if n >= 5:
        mid = len(xs)//2
        def _2peak_expr(k1,a1,c1,k2,a2,c2):
            t1 = f"{_f(k1)}/(1+({_f(a1)}({_xc(c1)}))^2)" if abs(k1)>0.01 else ""
            t2 = f"{_f(k2)}/(1+({_f(a2)}({_xc(c2)}))^2)" if abs(k2)>0.01 else ""
            if t1 and t2: return t1 + " + " + t2
            return t1 or t2 or "0"
        _try_fit(
            lambda x, k1,a1,c1,k2,a2,c2: k1/(1+(a1*(x+c1))**2) + k2/(1+(a2*(x+c2))**2),
            _2peak_expr,
            "2peak", 4,
            p0=[1.0,1.0,-float(xs[0]),1.0,1.0,-float(xs[mid])],
            bounds=([-50,0.01,-50,-50,0.01,-50],[50,10.0,50,50,10.0,50]),
        )

    # ═══ RATIONAL: a*f(x) + b*g(x) + c ═══
    safe = np.abs(xs) > 0.5
    if np.sum(safe) >= 2:
        xs_s, ys_s = xs[safe], ys[safe]
        combos = [
            # (f1, f2, display_name, complexity)
            (lambda x: 1.0/x,       None,           "1/x",        2),
            (lambda x: 1.0/x**2,    None,           "1/x^2",      2),
            (lambda x: 1.0/x**3,    None,           "1/x^3",      3),
            (lambda x: x/(x**2+1),  None,           "x/(x^2+1)",  3),
            (lambda x: x**2/(x**2+1), None,         "x^2/(x^2+1)",3),
            (lambda x: 1.0/(x**2+1),None,           "1/(x^2+1)",  3),
            (lambda x: x,           lambda x: 1.0/x,"x+1/x",      2),
            (lambda x: x,           lambda x: 1.0/x**2,"x+1/x^2", 2),
            (lambda x: x**2,        lambda x: 1.0/x,"x^2+1/x",    2),
            (lambda x: x**2,        lambda x: 1.0/x**2,"x^2+1/x^2",2),
            (lambda x: x**3,        lambda x: 1.0/x,"x^3+1/x",    3),
            (lambda x: x,           lambda x: 1.0/x**3,"x+1/x^3", 3),
            (lambda x: x,           lambda x: x**2,  "x+x^2",      2),
            (lambda x: x,           lambda x: x**3,  "x+x^3",      3),
            (lambda x: x**2,        lambda x: x**3,  "x^2+x^3",    3),
            (lambda x: x,           lambda x: x**4,  "x+x^4",      3),
            (lambda x: x**2,        lambda x: x**4,  "x^2+x^4",    3),
            (lambda x: x**3,        lambda x: x**4,  "x^3+x^4",    4),
            (lambda x: np.sqrt(np.abs(x))*np.sign(x), None, "sqrt(abs(x))*sign(x)", 3),
            (lambda x: np.abs(x),   None,           "abs(x)",         2),
            (lambda x: np.abs(x)*np.sign(x), None,  "abs(x)sign(x)", 2),
            (lambda x: x*np.abs(x), None,           "x abs(x)",       3),
            (lambda x: 1.0/(np.abs(x)+1), None,     "1/(abs(x)+1)",   3),
            (lambda x: x/(np.abs(x)+1), None,       "x/(abs(x)+1)",   3),
            (lambda x: np.exp(-x**2), None,          "exp(-x^2)",   4),
            (lambda x: np.exp(-np.abs(x)), None,     "exp(-abs(x))",   4),
            (lambda x: np.log(np.abs(x)+1)*np.sign(x), None, "ln(abs(x)+1)sign(x)", 4),
            (lambda x: np.tanh(x),  None,           "tanh(x)",      4),
            (lambda x: x/np.sqrt(x**2+1), None,     "x/sqrt(x^2+1)", 4),
        ]
        for f1, f2, name, cpx in combos:
            try:
                cols = [f1(xs_s)]
                if f2 is not None: cols.append(f2(xs_s))
                cols.append(np.ones(len(xs_s)))
                A = np.column_stack(cols)
                params, _, _, _ = np.linalg.lstsq(A, ys_s, rcond=None)
                a_r = params[0]
                b_r = params[1] if len(params) > 2 else 0
                c_r = params[-1]
                # Decide which terms to keep (impact > 0.1 units AND _f renders non-zero)
                keep_a = False
                keep_b = False
                keep_c = abs(c_r) > 1e-9 and _f(abs(c_r)) not in ("0", "0.0")
                if abs(a_r) > 1e-9 and _f(abs(a_r)) not in ("0", "0.0"):
                    f1_vals = f1(xs_s)
                    impact1 = abs(a_r) * max(abs(np.min(f1_vals)), abs(np.max(f1_vals)))
                    if impact1 > 0.1 or not f2:
                        keep_a = True
                if f2 is not None and abs(b_r) > 1e-9 and _f(abs(b_r)) not in ("0", "0.0"):
                    f2_vals = f2(xs_s)
                    impact2 = abs(b_r) * max(abs(np.min(f2_vals)), abs(np.max(f2_vals)))
                    if impact2 > 0.1:
                        keep_b = True
                # Re-fit with only the kept terms so func matches expr exactly
                try:
                    refit_cols = []
                    refit_names = []  # variable name for each kept term
                    if keep_a:
                        refit_cols.append(f1(xs_s))
                        refit_names.append(name if f2 is None else name.split("+")[0])
                    if keep_b:
                        refit_cols.append(f2(xs_s))
                        refit_names.append(name.split("+")[1])
                    if keep_c:
                        refit_cols.append(np.ones(len(xs_s)))
                    if len(refit_cols) >= 1:
                        A_refit = np.column_stack(refit_cols)
                        p_refit, _, _, _ = np.linalg.lstsq(A_refit, ys_s, rcond=None)
                        # Build func and expr from refitted params
                        _idx = 0
                        _fa = 0.0; _fb = 0.0; _fc = 0.0
                        parts = []
                        if keep_a:
                            _fa = p_refit[_idx]
                            parts.append(_term(_fa, name if f2 is None else name.split("+")[0], len(parts)==0))
                            _idx += 1
                        if keep_b:
                            _fb = p_refit[_idx]
                            parts.append(_term(_fb, name.split("+")[1]))
                            _idx += 1
                        if keep_c:
                            _fc = p_refit[_idx]
                            parts.append(_term(_fc, ""))
                        expr = " ".join(parts) if parts else "0"
                        if f2 is not None:
                            func = lambda x, _a=_fa, _b=_fb, _c=_fc, _f1=f1, _f2=f2: _a*_f1(x)+_b*_f2(x)+_c
                        else:
                            func = lambda x, _a=_fa, _c=_fc, _f1=f1: _a*_f1(x)+_c
                        m = mse(func)
                    else:
                        # Nothing kept — skip this candidate
                        continue
                except Exception:
                    continue
                candidates.append((cpx, m, name, expr, func))
            except: pass

    # ═══ TRIG ═══
    if n >= 3:
        for b_try in np.linspace(0.1, 2.0, 20):
            A = np.column_stack([np.sin(b_try*xs), xs, np.ones(n)])
            try:
                p, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
                func = lambda x, _a=p[0], _b=b_try, _c=p[1], _d=p[2]: _a*np.sin(_b*x)+_c*x+_d
                m = mse(func)
                parts = []
                if abs(p[0])>1e-9: parts.append(f"{_f(p[0])}sin({_f(b_try)}x)")
                if abs(p[1])>1e-9: parts.append(_term(p[1],"x"))
                if abs(p[2])>1e-9: parts.append(_term(p[2],""))
                candidates.append((8, m, "sin+lin", " ".join(parts) or "0", func))
            except: pass

    # ═══ COSINE ═══
    if n >= 2:
        for b_try in np.linspace(0.05, 2.0, 20):
            A = np.column_stack([1-np.cos(b_try*xs), np.ones(n)])
            try:
                p, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
                func = lambda x, _a=p[0], _b=b_try, _d=p[1]: _a*(1-np.cos(_b*x))+_d
                m = mse(func)
                expr = f"{_f(p[0])}(1-cos({_f(b_try)}x))"
                if abs(p[1])>1e-9: expr += f" {'+'if p[1]>0 else '-'} {_f(abs(p[1]))}"
                candidates.append((7, m, "cos_shift", expr, func))
            except: pass

    # ═══ POWER ═══
    if xs[-1] > 0.5:
        for p_try in [0.5, 1.5, 2.0, 2.5, 3.0]:
            A = np.column_stack([np.power(np.maximum(xs,0.001),p_try), np.ones(n)])
            try:
                p, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
                func = lambda x, _a=p[0], _p=p_try, _d=p[1]: _a*np.power(np.maximum(x,0.001),_p)+_d
                m = mse(func)
                expr = f"{_f(p[0])}x^{_f(p_try)}"
                if abs(p[1])>1e-9: expr += f" {'+'if p[1]>0 else '-'} {_f(abs(p[1]))}"
                candidates.append((3, m, f"pow{p_try}", expr, func))
            except: pass

    if not candidates:
        A = np.column_stack([xs, np.ones(n)])
        p, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
        func = lambda x, _a=p[0], _b=p[1]: _a*x+_b
        return [(1, mse(func), "linear", (_term(p[0],"x",True) + (" "+_term(p[1],"") if abs(p[1])>1e-9 else "")) or "0", func)]

    # Score: mse * (1 + 0.5*cpx)  — heavier complexity penalty
    for i, (cpx, m, name, expr, func) in enumerate(candidates):
        candidates[i] = (m * (1 + 0.5*cpx), m, name, expr, func)

    # Filter out candidates that leave the F8 grid box within [x_lo, x_hi]
    before = len(candidates)
    candidates = [c for c in candidates if not out_of_bounds(c[4])]
    removed = before - len(candidates)
    if removed:
        log.info("Boundary filter: removed %d candidates that exit the F8 box", removed)

    # Filter out candidates with poor accuracy (MSE > 5% of y-range)
    y_range = float(np.max(ys) - np.min(ys))
    mse_limit = max(0.5, (0.05 * y_range) ** 2)  # 5% of range, squared
    before = len(candidates)
    candidates = [c for c in candidates if c[1] < mse_limit or c[1] < 0.01]
    if len(candidates) < before:
        log.info("Accuracy filter: removed %d candidates with MSE > %.2f", before - len(candidates), mse_limit)

    # Deduplicate by expression string (avoid 12 identical sin candidates)
    seen = set()
    unique = []
    for c in candidates:
        if c[3] not in seen:
            seen.add(c[3])
            unique.append(c)
    candidates = unique

    candidates.sort(key=lambda c: c[0])

    log.info("--- %d candidates ---", len(candidates))
    for i, (sc, m, name, expr, func) in enumerate(candidates):
        log.info("  #%d [%s] score=%.4f mse=%.6f  %s", i+1, name, sc, m, expr[:80])

    return candidates


# ─── Fitting: Piecewise Linear ───────────────────────────────────────────────

def fit_piecewise_linear(pts):
    """Piecewise linear through points, origin = first point."""
    ox, oy = pts[0][0], pts[0][1]
    rel = [(p[0] - ox, p[1] - oy) for p in pts]
    rel.sort(key=lambda p: p[0])
    n = len(rel)

    if n < 2:
        return "0", lambda x: 0

    if n == 2:
        x1, y1 = rel[1]
        if abs(x1) < 1e-9:
            return _f(y1), lambda x: y1
        a = y1 / x1
        return _term(a, "x", True), lambda x, _a=a: _a * x

    # Build segments
    segs = []
    for i in range(n - 1):
        x0, y0 = rel[i]
        x1, y1 = rel[i + 1]
        dx = x1 - x0
        a = (y1 - y0) / dx if abs(dx) > 1e-12 else 0
        segs.append((x0, x1, a, y0))

    # For Graphwar: fit a polynomial that approximates the piecewise linear
    all_x = np.array([p[0] for p in rel])
    all_y = np.array([p[1] for p in rel])

    best_expr = ""
    best_func = None
    best_mse = 1e18

    for deg in range(1, min(8, n)):
        V = np.column_stack([all_x**k for k in range(deg, 0, -1)])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(V, all_y, rcond=None)
            func = lambda x, c=coeffs, d=deg: sum(c[i] * x**(d-i) for i in range(d))
            m = float(np.mean([(func(all_x[i]) - all_y[i])**2 for i in range(n)]))
            expr = build_poly_expr(list(coeffs) + [0])
            if m < best_mse:
                best_mse = m
                best_expr = expr
                best_func = func
                log.info("  pw_poly%d: mse=%.6f", deg, m)
        except Exception:
            pass

    if not best_func:
        a = all_y[-1] / all_x[-1] if abs(all_x[-1]) > 0.01 else 0
        best_expr = _term(a, "x", True)
        best_func = lambda x, _a=a: _a * x

    log.info("Piecewise linear → best: %s (mse=%.6f)", best_expr[:80], best_mse)
    return best_expr, best_func


# ─── Screen Overlay ──────────────────────────────────────────────────────────

def show_frame():
    """F8: show thin red border at calibrated area."""
    try:
        root = tk.Tk()
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.attributes('-topmost', True)
        root.attributes('-transparentcolor', 'white')
        root.overrideredirect(True)
        root.geometry(f"{sw}x{sh}+0+0")
        root.configure(bg='white')
        canvas = tk.Canvas(root, bg='white', highlightthickness=0)
        canvas.pack(fill='both', expand=True)
        x0, y0 = cal_tl
        x1, y1 = cal_br
        canvas.create_rectangle(x0, y0, x1, y1, outline='red', width=2)
        cx, cy = (x0+x1)//2, (y0+y1)//2
        canvas.create_line(cx-15, cy, cx+15, cy, fill='red', width=1)
        canvas.create_line(cx, cy-15, cx, cy+15, fill='red', width=1)
        root.after(3000, root.destroy)
        root.mainloop()
    except Exception as e:
        log.info("Frame error: %s", e)


def show_overlay(func, grid_pts=None, duration_ms=2000):
    """Overlay: red dots = click points, green = f(x) with game's y-offset.
    Uses ABSOLUTE grid x. Game adds y-offset so f(player_x) = player_y.
    If grid_pts is None, falls back to recomputing from click_points."""
    try:
        root = tk.Tk()
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.attributes('-topmost', True)
        root.attributes('-transparentcolor', 'white')
        root.overrideredirect(True)
        root.geometry(f"{sw}x{sh}+0+0")
        root.configure(bg='white')
        canvas = tk.Canvas(root, bg='white', highlightthickness=0)
        canvas.pack(fill='both', expand=True)

        # Use provided grid_pts or recompute from click_points
        if grid_pts is None:
            grid_pts = [screen_to_grid(sx, sy) for sx, sy in click_points]

        for sx, sy in click_points:
            canvas.create_oval(sx-5, sy-5, sx+5, sy+5, fill='red', outline='red')

        if len(grid_pts) >= 2:
            px, py = grid_pts[0]
            offset = py - func(px)  # game's auto y-shift

            gx_lo = min(p[0] for p in grid_pts) - 2
            gx_hi = max(p[0] for p in grid_pts) + 2

            pts_scr = []
            for gx in np.linspace(gx_lo, gx_hi, 300):
                try:
                    gy = func(gx) + offset  # absolute grid y
                    sx, sy = grid_to_screen(gx, gy)
                    pts_scr.append((sx, sy))
                except Exception:
                    pass

            for i in range(len(pts_scr) - 1):
                canvas.create_line(pts_scr[i][0], pts_scr[i][1],
                                   pts_scr[i+1][0], pts_scr[i+1][1],
                                   fill='#00FF00', width=3)

            for gx, gy in grid_pts[:5]:
                fy = func(gx) + offset
                log.info("OVERLAY: grid(%.2f,%.2f) f+offset=%.3f data=%.3f err=%.3f",
                         gx, gy, fy, gy, fy - gy)

        root.after(duration_ms, root.destroy)
        root.mainloop()
    except Exception as e:
        log.info("Overlay error: %s", e)


# ─── Process ─────────────────────────────────────────────────────────────────

def process(mode="spline"):
    if not calibrated:
        print("[!] 请先按 F8 设定坐标纸")
        return
    if len(click_points) < 2:
        print("[!] 至少需要2个点")
        return

    grid_pts = [screen_to_grid(sx, sy) for sx, sy in click_points]
    log.info("Processing %d points, mode=%s", len(grid_pts), mode)

    if mode == "linear":
        expr, func = fit_piecewise_linear(grid_pts)
        px, py = grid_pts[0]
        offset = py - func(px)
        pyperclip.copy(expr)
        print(f"\n{'='*50}\n  {expr}\n{'='*50}")
        print("[Copied to clipboard]")
        threading.Thread(target=lambda: show_overlay(func), daemon=True).start()
    else:
        candidates = fit_single_expr(grid_pts)
        if not candidates:
            print("[!] 无法拟合"); return
        # Show GUI selector
        grid_pts_for_gui = grid_pts
        threading.Thread(target=lambda: show_selector(candidates, grid_pts_for_gui), daemon=True).start()


def show_selector(candidates, grid_pts):
    """GUI window: list all candidate functions, click to copy + preview.
    Step-family functions are always pinned to the top."""
    px, py = grid_pts[0]

    # Pin step-family candidates to the top
    step_names = {"step", "step+lin", "ramp"}
    step_cands = [c for c in candidates if c[2] in step_names]
    other_cands = [c for c in candidates if c[2] not in step_names]
    candidates = step_cands + other_cands

    root = tk.Tk()
    root.title("选择函数 — Graphwar")
    root.geometry("700x500")
    root.attributes('-topmost', True)

    tk.Label(root, text="点击选择函数 (自动复制+预览)", font=("", 12, "bold")).pack(pady=5)

    frame = tk.Frame(root)
    frame.pack(fill='both', expand=True, padx=10, pady=5)

    scrollbar = tk.Scrollbar(frame)
    scrollbar.pack(side='right', fill='y')

    listbox = tk.Listbox(frame, font=("Consolas", 11), yscrollcommand=scrollbar.set)
    listbox.pack(fill='both', expand=True)
    scrollbar.config(command=listbox.yview)

    for i, (score, mse, name, expr, func) in enumerate(candidates):
        display = f"[{name}] mse={mse:.4f}  |  {expr}"
        listbox.insert(tk.END, display)

    status = tk.Label(root, text="点击选择函数 (自动复制+预览)", font=("", 10), fg="gray")
    status.pack(pady=3)

    def on_select(event):
        sel = listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        score, mse, name, expr, func = candidates[idx]
        pyperclip.copy(expr)
        status.config(text=f"✓ 已复制: {expr}")
        log.info("User selected #%d [%s]: %s", idx+1, name, expr)
        # Show overlay preview with the exact grid_pts used for fitting
        threading.Thread(target=lambda: show_overlay(func, grid_pts), daemon=True).start()

    listbox.bind('<<ListboxSelect>>', on_select)

    # Double-click to copy and close
    def on_double(event):
        on_select(event)
        root.after(500, root.destroy)
    listbox.bind('<Double-Button-1>', on_double)

    tk.Button(root, text="关闭", command=root.destroy).pack(pady=5)
    root.mainloop()


# ─── Hotkey Handlers ─────────────────────────────────────────────────────────

def do_calibrate():
    global calibrating, clicking
    clicking = False
    calibrating = True
    print("\n[F8] 拖动: 左上角 → 右下角  (松开完成)")
    threading.Thread(target=show_frame, daemon=True).start()

def do_click():
    global clicking, click_points
    if not calibrated:
        print("[!] 请先按 F8 设定坐标纸")
        return
    if not clicking:
        click_points = []
        clicking = True
        print("\n[F10] 样条模式: 点击 起点→约束点→终点, 再按F10结束")
    else:
        clicking = False
        print("[F10] 结束, %d 个点" % len(click_points))
        threading.Thread(target=lambda: process("spline"), daemon=True).start()

def do_linear():
    global clicking, click_points
    if not calibrated:
        print("[!] 请先按 F8 设定坐标纸")
        return
    if not clicking:
        click_points = []
        clicking = True
        print("\n[F11] 线段模式: 点击 起点→约束点→终点, 再按F11结束")
    else:
        clicking = False
        print("[F11] 结束, %d 个点" % len(click_points))
        threading.Thread(target=lambda: process("linear"), daemon=True).start()


def do_trace():
    """F7: toggle mouse trajectory recording."""
    global trace_recording, trace_points
    if not trace_recording:
        trace_points = []
        trace_recording = True
        print("\n[F7] 轨迹录制中 — 拖动鼠标... (再按F7结束)")
    else:
        trace_recording = False
        n = len(trace_points)
        log.info("F7 trace: %d raw points", n)
        # Log all points with grid coords if calibrated
        for i, (sx, sy) in enumerate(trace_points):
            if calibrated:
                gx, gy = screen_to_grid(sx, sy)
                log.info("  trace[%d] screen=(%d,%d) grid=(%.2f,%.2f)", i, sx, sy, gx, gy)
            else:
                log.info("  trace[%d] screen=(%d,%d)", i, sx, sy)
        # Deduplicate close points
        clean = [trace_points[0]]
        for p in trace_points[1:]:
            dx = p[0] - clean[-1][0]
            dy = p[1] - clean[-1][1]
            if dx*dx + dy*dy > 4:
                clean.append(p)
        log.info("F7 trace: %d cleaned points", len(clean))
        for i, (sx, sy) in enumerate(clean):
            if calibrated:
                gx, gy = screen_to_grid(sx, sy)
                log.info("  clean[%d] screen=(%d,%d) grid=(%.2f,%.2f)", i, sx, sy, gx, gy)
            else:
                log.info("  clean[%d] screen=(%d,%d)", i, sx, sy)
        print("[F7] 录制结束, %d 点 → debug.log" % n)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════╗")
    print("║  Graphwar Function Generator                 ║")
    print("║  F7: 轨迹录制  F8: 坐标纸                   ║")
    print("║  F10: 样条  F11: 线段  ESC: 退出            ║")
    print("║  起点=原点(0,0), 坐标 (-25,15)→(25,-15)     ║")
    print("╚══════════════════════════════════════════════╝")

    start_listener()
    keyboard.add_hotkey("F7", lambda: threading.Thread(target=do_trace, daemon=True).start())
    keyboard.add_hotkey("F8", lambda: threading.Thread(target=do_calibrate, daemon=True).start())
    keyboard.add_hotkey("F10", lambda: threading.Thread(target=do_click, daemon=True).start())
    keyboard.add_hotkey("F11", lambda: threading.Thread(target=do_linear, daemon=True).start())
    print("\n[*] 请先按 F8 设定坐标纸...")
    try:
        keyboard.wait("esc")
    except KeyboardInterrupt:
        pass
    finally:
        stop_listener()
        print("[✓] Bye.")


if __name__ == "__main__":
    main()
