import numpy as np

def polyfit_arch(points_xy, deg=3):
    x = points_xy[:, 0]; y = points_xy[:, 1]
    w = np.ones_like(x)
    for _ in range(3):
        coeffs = np.polyfit(x, y, deg=deg, w=w)
        yhat = np.polyval(coeffs, x)
        resid = np.abs(y - yhat) + 1e-6
        w = 1.0 / resid
    return coeffs  # y = P(x)

def _poly_deriv(coeffs):
    # derivative coefficients for y' = P'(x)
    d = np.polyder(coeffs)
    return d

def _curve_samples(coeffs, xmin, xmax, n=512):
    xs = np.linspace(xmin, xmax, n)
    ys = np.polyval(coeffs, xs)
    return xs, ys

def _arc_length(xs, ys):
    dx = np.diff(xs)
    dy = np.diff(ys)
    seg = np.sqrt(dx*dx + dy*dy)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return s  # length at each sample

def equal_arclen_samples(coeffs, xmin, xmax, n=16, grid=1024):
    xs, ys = _curve_samples(coeffs, xmin, xmax, n=grid)
    s = _arc_length(xs, ys)
    if s[-1] < 1e-6:
        # degenerate; fall back to uniform x
        xs2 = np.linspace(xmin, xmax, n)
        ys2 = np.polyval(coeffs, xs2)
        t2 = np.linspace(0, 1, n)
        return np.stack([xs2, ys2, t2], axis=1)
    s_norm = s / s[-1]
    t_targets = np.linspace(0.0, 1.0, n)
    xs2 = np.interp(t_targets, s_norm, xs)
    ys2 = np.polyval(coeffs, xs2)
    return np.stack([xs2, ys2, t_targets], axis=1)  # columns: x, y, t

def project_points_to_poly(points_xy, coeffs, xmin, xmax, grid=1024):
    # Approximate orthogonal projection by nearest point on a dense polyline
    xs, ys = _curve_samples(coeffs, xmin, xmax, n=grid)
    s = _arc_length(xs, ys)
    s_norm = s / (s[-1] + 1e-9)
    curve = np.stack([xs, ys], axis=1)  # (G,2)

    diffs = points_xy[:, None, :] - curve[None, :, :]  # (N,G,2)
    d2 = np.sum(diffs * diffs, axis=2)                # (N,G)
    idx = np.argmin(d2, axis=1)                       # nearest curve sample
    # along-arch param t in [0,1], perp distance
    t = s_norm[idx]
    perp = np.sqrt(d2[np.arange(len(points_xy)), idx])
    # also return the curve point (anchor) hit
    proj_xy = curve[idx]
    return t, perp, proj_xy

