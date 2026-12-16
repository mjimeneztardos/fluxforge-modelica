"""Bivariate Akima interpolation using a tensor product of Hermite bases."""

import numpy as np
from .frontend import Unsupported


def extend(axis, z):
    """Two ghost intervals per side with linearly extrapolated secants."""

    def pad(a, w):
        if len(a) == 2:
            return (
                3 * a[0] - 2 * a[1],
                2 * a[0] - a[1],
                3 * w[0] - 2 * w[1],
                2 * w[0] - w[1],
            )
        outer = 2 * a[0] - a[2]
        inner = a[0] + a[1] - a[2]
        s0 = (w[1] - w[0]) / (a[1] - a[0])
        s1 = (w[2] - w[1]) / (a[2] - a[1])
        v = w[0] + (inner - a[0]) * (2 * s0 - s1)
        u = v + (outer - inner) * ((v - w[0]) / (inner - a[0]) + s0 - s1)
        return outer, inner, u, v

    xa, xb, a, b = pad(axis, z)
    xd, xc, d, c = pad(axis[::-1], z[::-1])
    return np.r_[xa, xb, axis, xc, xd], np.vstack([a, b, z, c, d])


def slopes(a, z):
    s = np.diff(z, axis=0) / np.diff(a)[:, None]
    delta = np.abs(np.diff(s, axis=0))
    left, right = delta[2:], delta[:-2]
    w = np.divide(
        left, left + right, where=left + right > 0, out=np.full_like(left, 0.5)
    )
    return w * s[1:-2] + (1 - w) * s[2:-1], w


def patches(x, y, z):
    yg, ext = extend(y, z.T)
    xg, ext = extend(x, ext.T)
    dx, wx = slopes(xg, ext[:, 2:-2])
    dy, wy = slopes(yg, ext[2:-2, :].T)
    dy, wy = dy.T, wy.T
    ds = np.diff(ext[1:-1, 1:-1], axis=1) / np.diff(yg[1:-1])
    cross = np.diff(ds, axis=0) / np.diff(xg[1:-1])[:, None]
    dxy = wx * (wy * cross[:-1, :-1] + (1 - wy) * cross[:-1, 1:]) + (1 - wx) * (
        wy * cross[1:, :-1] + (1 - wy) * cross[1:, 1:]
    )
    return np.block([[z, dy], [dx, dxy]])


def basis(a, k, extra):
    # Rows convert values and first derivatives at cell corners to powers
    # of the distance from the lower corner, with linear tails.
    n = len(a)
    if k in (-1, n - 1):
        i = 0 if k < 0 else n - 1
        B = np.eye(2)[: (1 if extra == "HoldLastPoint" else 2)]
        return [i, n + i], B, a[i]
    h = a[k + 1] - a[k]
    mat = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [-3 / h**2, 3 / h**2, -2 / h, -1 / h],
            [2 / h**3, -2 / h**3, 1 / h**2, 1 / h**2],
        ]
    )
    return [k, k + 1, n + k, n + k + 1], mat, a[k]


def bicubic(u, v, table, extra):
    from .tables import interp, pieces, number

    x, y = table[1:, 0], table[0, 1:]
    z = table[1:, 1:]
    if (
        extra not in ("HoldLastPoint", "LastTwoPoints")
        or min(z.shape) < 1
        or max(z.shape) > 128
        or z.size > 192
    ):
        raise Unsupported("bivariate spline policy or size")
    if (
        not np.isfinite(table).all()
        or np.any(np.diff(x) <= 0)
        or np.any(np.diff(y) <= 0)
    ):
        raise Unsupported("invalid spline grid")
    if len(x) == 1:
        return interp(v, y, z[0], "ContinuousDerivative", extra)
    if len(y) == 1:
        return interp(u, x, z[:, 0], "ContinuousDerivative", extra)
    coeff = patches(x, y, z)

    def horner(arg, base, terms):
        p = terms[-1]
        for t in reversed(terms[:-1]):
            p = "(" + t + " + (" + arg + " - " + number(base) + ") * " + p + ")"
        return p

    rows = []
    for i in range(-1, len(x)):
        a, X, x0 = basis(x, i, extra)
        row = []
        for j in range(-1, len(y)):
            b, Y, y0 = basis(y, j, extra)
            cell = X @ coeff[np.ix_(a, b)] @ Y.T
            if not np.isfinite(cell).all():
                raise Unsupported("nonfinite spline coefficient")
            row.append(
                horner(u, x0, [horner(v, y0, list(map(number, w))) for w in cell])
            )
        rows.append(pieces(v, y, row, closed_end=True))
    return pieces(u, x, rows, closed_end=True)
