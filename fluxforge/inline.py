"""Compile RK4 against the unsolved, index-regularized stage equations.

The continuous solution used for the FMI observations, initialization and
Jacobians is independent of this second solve. No reduced RHS is used to
form the stage residuals. Keep the reference RHS for fractional steps.
"""

import casadi as ca
import numpy as np

from .forcing import harmonic_group
from .frontend import vec
from .reduce import eliminate, replace


def _affine(expr, q):
    """Prove affine dependence with constant coefficients by DAG traversal.
    A zero second derivative alone is unsafe for piecewise functions.
    """
    keys = {v.name() for v in ca.vertsplit(q)}
    dep = {}
    for root in ca.vertsplit(expr):
        stack = [root]
        while stack:
            x = stack[-1]
            k = x.element_hash()
            if k in dep:
                stack.pop()
                continue
            children = [x.dep(j) for j in range(x.n_dep())]
            pending = [c for c in children if c.element_hash() not in dep]
            if pending:
                stack.extend(pending)
                continue
            stack.pop()
            active = [dep[c.element_hash()] for c in children]
            dep[k] = (x.is_symbolic() and x.name() in keys) or any(active)
            if not any(active):
                continue
            if x.op() in (ca.OP_ADD, ca.OP_SUB, ca.OP_TWICE, ca.OP_NEG):
                continue
            if x.op() == ca.OP_MUL and any(c.is_constant() for c in children):
                continue
            if x.op() == ca.OP_DIV and children[1].is_constant():
                continue
            return False
    return True


def _stage_map(p, h):
    w = vec(p.stage_variables)
    t = p.t
    x = vec([s.sym for s in p.states])
    rates = [
        next(i for i, wi in enumerate(p.stage_variables) if wi.name() == v.name())
        for v in p.rates
    ]
    # Introduce all four copies before algebraic elimination. Explicit stages
    # form a block lower triangular system. Respect that order for pivoting.
    variables = []
    blocks = []
    K = []
    for j, a in enumerate((0.0, 0.5, 0.5, 1.0)):
        v = ca.SX.sym("k" + str(j), w.numel())
        stage_x = x if j == 0 else x + (a * h) * K[-1]
        blocks.append(
            ca.substitute(
                p.stage_residual, ca.vertcat(w, t, x), ca.vertcat(v, t + a * h, stage_x)
            )
        )
        variables.append(ca.vertsplit(v))
        K.append(v[rates])
    xn = x + (h / 6.0) * (K[0] + 2 * K[1] + 2 * K[2] + K[3])
    trace = {"static_pivots": 0}
    # Only stage rates pass between blocks. Eliminate in each block with the
    # preceding rates still symbolic, then substitute them into the shared DAG.
    table = {}
    for block, unknowns, rate in zip(blocks, variables, K):
        solved, rest, left = eliminate(ca.vertsplit(block), unknowns, trace)
        if left or rest:
            raise ValueError("unresolved stage equations")
        expr = replace(replace(rate, solved), table)
        for k, v in zip(ca.vertsplit(rate), ca.vertsplit(expr)):
            table[k.name()] = (k, v)
    return replace(xn, table), trace["static_pivots"]


def _reference(p, h):
    nx = len(p.states)
    x = p.q[:nx]
    f = ca.Function("continuous_check", [p.t, p.q], [p.h[:nx]])
    k = []
    for a in (0.0, 0.5, 0.5, 1.0):
        q = p.q if not k else ca.vertcat(x + a * h * k[-1], p.q[nx:, :])
        k.append(f(p.t + a * h, q))
    return x + h / 6 * (k[0] + 2 * k[1] + 2 * k[2] + k[3])


def specialize(p, h, mode, batch):
    if mode not in ("auto", "classic", "stages"):
        raise ValueError("invalid kernel option")
    if batch < 1 or batch > 1024:
        raise ValueError("batch must be 1..1024")
    meta = {"method": "classic", "batch": 1, "stage_pivots": 0}
    p.stats["integration"] = meta

    def skip(reason):
        if mode == "stages":
            raise ValueError("stage specialization: " + reason)
        meta.update(method="classic", batch=1, reason=reason)
        return None, None, None

    nx = len(p.states)
    if mode == "classic":
        return skip("requested reference kernel")
    if not nx:
        return skip("algebraic model")
    if p.z:
        return skip("implicit residual requires a stage solve")
    if p.checks.numel() and not p.checks.is_constant():
        return skip("runtime assertions")
    if mode == "auto" and (len(p.stage_variables) > 800 or nx > 96):
        return skip("stage expansion size budget")
    try:
        update, pivots = _stage_map(p, h)
        meta["stage_pivots"] = pivots
        meta["stage_equations"] = 4 * p.stage_residual.numel()
        affine = _affine(update, p.q)
        if affine:
            M = ca.jacobian(update, p.q)
            b = ca.substitute(update, p.q, ca.SX.zeros(p.q.shape))
            update = M @ p.q + b
        ref = _reference(p, h)
        check = ca.Function("check_step", [p.t, p.q], [update, ref], {"cse": True})
        start = np.asarray(p.x0 + p.u0)
        maxerr = 0.0
        for j in range(4):
            test = (
                start
                + np.maximum(1.0, abs(start))
                * np.sin(np.arange(start.size) + j)
                * j
                * 1e-4
            )
            actual, expected = (np.array(v).reshape(-1) for v in check(j * h, test))
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                return skip("stage verification outside numeric domain")
            maxerr = max(
                maxerr, float(np.max(abs(actual - expected) / (1 + abs(expected))))
            )
        if maxerr > 2e-11:
            return skip("stage map disagrees with continuous reference")
        meta.update(method="affine" if affine else "fused", probe_relative_error=maxerr)
        group = guard = None
        # Constant inputs across one communication interval. Compose the
        # affine RK polynomial itself, not the exact flow of the ODE.
        if affine and b.is_constant() and M.is_constant() and batch > 1:
            n = p.q.numel()
            transition = np.eye(n + 1)
            transition[:nx, :n] = np.array(ca.DM(M))
            transition[:nx, -1] = np.array(ca.DM(b)).ravel()
            with np.errstate(over="ignore", invalid="ignore"):
                P = np.linalg.matrix_power(transition, batch)
            if np.isfinite(P).all() and np.max(abs(P)) < 1e8:
                group = ca.SX(ca.sparsify(ca.DM(P[:nx, :]))) @ ca.vertcat(p.q, 1)
                meta["batch"] = batch
        elif affine and M.is_constant() and batch > 1:
            group, guard = harmonic_group(M, b, p.q, p.t, batch, h, _affine)
            if group is not None:
                meta["batch"] = batch
                meta["time_forcing"] = True
        if group is not None:
            # Probe the composed path against repeated ungrouped updates.
            if guard is None:
                guard = ca.SX(1)
            bulk = ca.Function("bulk_probe", [p.t, p.q], [group, guard])
            single = ca.Function("one_probe", [p.t, p.q], [update])
            for t0 in (0.0, 0.123, 1.25, 7.0):
                v = start.copy()
                estimate, can_use = bulk(t0, v)
                if not bool(can_use):
                    continue
                for k in range(batch):
                    v[:nx] = np.array(single(t0 + k * h, v)).reshape(-1)
                if not np.allclose(
                    np.array(estimate).reshape(-1), v[:nx], rtol=5e-11, atol=5e-12
                ):
                    meta.update(batch=1, group_rejected="failed repeated-step check")
                    group = guard = None
                    break
        return update, group, guard
    except (RuntimeError, ValueError, ArithmeticError, RecursionError) as e:
        return skip(str(e)[:160])
