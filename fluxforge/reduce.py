"""Sparse elimination, constraint differentiation and local state selection."""

import heapq
import copy
import math
from dataclasses import dataclass

import casadi as ca
import numpy as np

from .frontend import Unsupported, vec


def replace(expr, mapping):
    if not mapping:
        return expr
    return ca.substitute(
        expr,
        vec([p[0] for p in mapping.values()]),
        vec([p[1] for p in mapping.values()]),
    )


def sublist(xs, mapping):
    return ca.vertsplit(replace(vec(xs), mapping)) if xs else []


def subst_map(a, b):
    if not a:
        return {}
    res = sublist([x[1] for x in a.values()], b)
    return {k: (a[k][0], v) for k, v in zip(a, res)}


def symbols(expr):
    return {p.name() for p in ca.symvar(expr)}


@dataclass
class Row:
    a: dict
    b: ca.SX
    blocked: set
    scale: float


def split_row(r, unknown):
    """Collect literal coefficients. A symbol occurring in an opaque term
    (including a branch guard) is forbidden as a pivot for this row."""
    coeff = {}
    rhs = ca.SX(0)
    stack = [(r, 1.0)]
    while stack:
        item, c = stack.pop()
        k = item.op()
        if item.is_symbolic() and item.name() in unknown:
            n = item.name()
            coeff[n] = coeff.get(n, 0.0) + c
        elif k in (ca.OP_ADD, ca.OP_SUB):
            stack.append((item.dep(0), c))
            stack.append((item.dep(1), c if k == ca.OP_ADD else -c))
        elif k in (ca.OP_NEG, ca.OP_TWICE):
            stack.append((item.dep(0), -c if k == ca.OP_NEG else 2 * c))
        elif k == ca.OP_MUL and item.dep(0).is_constant():
            stack.append((item.dep(1), c * float(item.dep(0))))
        elif k in (ca.OP_MUL, ca.OP_DIV) and item.dep(1).is_constant():
            d = float(item.dep(1))
            stack.append((item.dep(0), c * d if k == ca.OP_MUL else c / d))
        else:
            rhs = rhs + item * c
    coeff = {k: v for k, v in coeff.items() if v}
    if not all(map(math.isfinite, coeff.values())):
        raise ValueError("nonfinite coefficient")
    return Row(
        coeff, rhs, symbols(rhs) & unknown, max(map(abs, coeff.values()), default=0.0)
    )


def combine(row, sym):
    return sum((v * sym[k] for k, v in row.a.items()), row.b)


def rational_constant_system(rows, unknown):
    """Compile small constant systems at rational precision before rounding.
    Input coefficients have already been parsed to binary64. Interpret their
    shortest round-trip decimal spellings as rationals.
    """
    from fractions import Fraction

    def rational(v):
        return Fraction(str(float(v)))

    mat = [{k: rational(v) for k, v in row.a.items()} for row in rows.values()]
    rhs = [-rational(r.b) for r in rows.values()]
    keys = list(unknown)
    for i, k in enumerate(keys):
        pivot = max(range(i, len(mat)), key=lambda j: abs(mat[j].get(k, 0)))
        mat[i], mat[pivot] = mat[pivot], mat[i]
        rhs[i], rhs[pivot] = rhs[pivot], rhs[i]
        diag = mat[i].pop(k, None)
        if not diag:
            raise ValueError("singular constant linear system")
        for j in range(i + 1, len(mat)):
            weight = mat[j].pop(k, 0) / diag
            if not weight:
                continue
            for n, c in mat[i].items():
                mat[j][n] = mat[j].get(n, 0) - weight * c
            rhs[j] -= weight * rhs[i]
        mat[i] = {n: c / diag for n, c in mat[i].items() if c}
        rhs[i] /= diag
    x = {}
    for k, a, b in reversed(list(zip(keys, mat, rhs))):
        x[k] = b - sum(c * x[j] for j, c in a.items())
    return {k: (unknown[k], ca.SX(float(x[k]))) for k in keys}


def eliminate(equations, variables, stats):
    """Static scalar pivots with sparse Markowitz scoring and thresholding.
    Keep symbolic or potentially vanishing divisors for the implicit kernel.
    """
    unknown = {v.name(): v for v in variables}
    rows = {i: split_row(r, unknown.keys()) for i, r in enumerate(equations)}
    if 0 < len(rows) == len(unknown) <= 96 and all(
        r.b.is_constant() for r in rows.values()
    ):
        stats["static_pivots"] += len(rows)
        stats["rational_pivots"] = stats.get("rational_pivots", 0) + len(rows)
        return rational_constant_system(rows, unknown), [], []
    incident = {k: set() for k in unknown}
    for i, r in rows.items():
        for c in r.a.keys() | r.blocked:
            incident[c].add(i)
    # Keep only each row's best admissible pivot in a lazy priority queue.
    # A pivot changes its neighboring rows and the degrees of affected columns.
    queue = []
    latest = {}

    def schedule(idx):
        row = rows[idx]
        latest.pop(idx, None)
        scale = max(map(abs, row.a.values()), default=0.0)
        if scale <= row.scale * 2e-14:
            return
        best = None
        for name, c in row.a.items():
            if name in row.blocked or abs(c) < max(0.05 * scale, 2e-14 * row.scale):
                continue
            degree = len(incident[name])
            score = (
                bool(row.blocked),
                (len(row.a) + len(row.blocked) - 1) * (degree - 1),
                -abs(c) / scale,
                degree + len(row.a),
                idx,
                name,
            )
            if best is None or score < best:
                best = score
        if best:
            latest[idx] = best
            heapq.heappush(queue, best)

    for i in rows:
        schedule(i)
    tape = []
    while queue:
        best = heapq.heappop(queue)
        idx, name = best[-2:]
        if latest.get(idx) is not best:
            continue
        del latest[idx]
        pivot = rows.pop(idx)
        changed = pivot.a.keys() | pivot.blocked
        dirty = set(incident[name]) - {idx}
        for c in changed:
            incident[c].discard(idx)
        coef = pivot.a.pop(name)
        sym = unknown.pop(name)
        expr = -combine(pivot, unknown) / coef
        tape.append((sym, expr))
        for j in sorted(incident.pop(name)):
            r = rows[j]
            old = r.a.keys() | r.blocked
            if name in r.blocked:
                # Rebuild exactly when substituting through a nonlinear subtree.
                tmp = combine(r, {**unknown, name: sym})
                new = split_row(ca.substitute(tmp, sym, expr), unknown.keys())
                rows[j] = r = new
            else:
                factor = r.a.pop(name) / coef
                for k, v in pivot.a.items():
                    value = r.a.get(k, 0.0) - factor * v
                    if value:
                        r.a[k] = value
                    else:
                        r.a.pop(k, None)
                r.b = r.b - factor * pivot.b
                r.blocked |= pivot.blocked
                r.scale = max(r.scale, abs(factor) * pivot.scale)
            now = r.a.keys() | r.blocked
            changed.update(old ^ now)
            for k in old - now - {name}:
                incident[k].discard(j)
            for k in now - old:
                incident[k].add(j)
        for c in changed - {name}:
            dirty.update(incident[c])
        for j in sorted(dirty):
            schedule(j)
        if len(queue) > max(256, 4 * len(latest)):
            queue = list(latest.values())
            heapq.heapify(queue)
        stats["static_pivots"] += 1
    solved = {}
    for sym, expr in reversed(tape):
        use = {k: solved[k] for k in sorted(symbols(expr) & solved.keys())}
        solved[sym.name()] = (sym, replace(expr, use))
    return solved, [combine(r, unknown) for r in rows.values()], list(unknown.values())


@dataclass
class Program:
    states: list
    inputs: list
    observed: list
    z: list
    t: ca.SX
    q: ca.SX
    g: ca.SX
    h: ca.SX
    x0: list
    u0: list
    z0: list
    stats: dict
    checks: ca.SX
    diagnostic: ca.SX
    init_residual: ca.SX
    stage_residual: ca.SX
    stage_variables: list
    rates: list
    native_calls: tuple = ()


def numeric(expr, inputs, values):
    fun = ca.Function("probe", [vec(inputs)], [expr])
    return np.array(fun(ca.DM(values)), dtype=float)


def check_initial_aliases(model):
    """Prove contradictions using only equality and literal assignments.
    At initialization time both equation sections must hold simultaneously.
    """
    parent = {}
    literal = {}
    labels = {f.sym.name(): f.name for f in model.fields}

    def root(k):
        while k in parent:
            k = parent[k]
        return k

    for e in model.eq + model.init:
        if e.op() == ca.OP_SUB:
            a, b = e.dep(0), e.dep(1)
        elif e.is_symbolic():
            a, b = e, ca.SX(0)
        elif e.op() == ca.OP_NEG and e.dep(0).is_symbolic():
            a, b = e.dep(0), ca.SX(0)
        else:
            continue
        if not a.is_symbolic():
            a, b = b, a
        if not a.is_symbolic() or a.name() not in labels:
            continue
        left = root(a.name())
        if b.is_symbolic() and b.name() in labels:
            right = root(b.name())
            if left == right:
                continue
            parent[right] = left
            val = literal.pop(right, None)
        elif b.is_constant():
            val = float(b)
        else:
            continue
        if val is None:
            continue
        if left in literal and not math.isclose(
            val, literal[left], rel_tol=1e-12, abs_tol=1e-13
        ):
            raise ValueError(
                f"inconsistent initialization: {labels[left]} constrained to {val} and {literal[left]}"
            )
        literal[left] = val


def chart_candidates(model):
    """Expose preferred coordinates to constraint differentiation on a private copy.

    Keep the original equations. Adding a selected algebraic as a provisional
    state replaces its algebraic unknown by its rate. No new independent
    degree of freedom is assumed. All constraints must still be satisfied.
    """
    chart = copy.copy(model)
    chart.fields = [copy.copy(f) for f in model.fields]
    chart.der = model.der.copy()
    promoted = {}
    for f in chart.fields:
        if f.role in ("algebraic", "output") and f.select in ("Prefer", "Always"):
            f.role = "state"
            name = f.sym.name()
            chart.der[name] = ca.SX.sym("rate_" + name)
            promoted["rate_" + name] = "der(" + f.name + ")"
    states = [f for f in chart.fields if f.role == "state"]
    xs = vec([f.sym for f in states])
    ds = vec([chart.der[f.sym.name()] for f in states])
    # Derivatives of purely algebraic coordinate identities can supply start
    # guesses, in particular for steady-state specifications on either chart.
    rows = list(model.init) + list(model.eq)
    for e in model.eq:
        if symbols(e) <= chart.der.keys():
            rows.append(ca.jtimes(e, xs, ds))
    known = {}
    for _ in range(12):
        before = len(known)
        for e in rows:
            residual = replace(
                e, {k: known[k] for k in sorted(symbols(e) & known.keys())}
            )
            sy = ca.symvar(residual)
            if len(sy) != 1 or not ca.is_linear(residual, sy[0]):
                continue
            slope = ca.jacobian(residual, sy[0])
            if not slope.is_constant() or float(slope) == 0:
                continue
            value = -ca.substitute(residual, sy[0], ca.SX(0)) / slope
            if value.is_constant() and math.isfinite(float(value)):
                known[sy[0].name()] = (sy[0], value)
        if len(known) == before:
            break
    for f in chart.fields:
        if f.fixed or f.role in ("input", "parameter"):
            continue
        if f.sym.name() in known:
            f.start = known[f.sym.name()][1]
        elif f.select in ("Prefer", "Always") and ca.SX(f.start).is_zero():
            f.start = ca.SX(1.0)
    return chart, promoted


def lower(model):
    check_initial_aliases(model)
    try:
        p = reduce_chart(model)
        if getattr(model, "mixed", False):
            from .hybrid import attach

            return attach(p, model)
        return p
    except (ValueError, np.linalg.LinAlgError) as e:
        retry = (
            "structurally singular reduced system",
            "singular constraint chart",
            "invalid initialization residual",
            "SVD did not converge",
        )
        if (
            not str(e).startswith(retry)
            or len(model.eq) > 192
            or not any(
                f.role == "state" and f.select in ("Avoid", "Never")
                for f in model.fields
            )
            or not any(f.select in ("Prefer", "Always") for f in model.fields)
        ):
            raise
        if getattr(model, "mixed", False):
            raise
        alt, promoted = chart_candidates(model)
        p = reduce_chart(alt)
        p.stats["alternative_chart"] = True
        p.stats["promoted_rates"] = promoted
        return p


def reduce_chart(model):
    fields = model.fields
    states = [f for f in fields if f.role == "state"]
    inputs = [f for f in fields if f.role == "input"]
    alg = [f for f in fields if f.role in ("algebraic", "output")]
    xs = [f.sym for f in states]
    us = [f.sym for f in inputs]
    ds = [model.der[x.name()] for x in xs]
    w = ds + [f.sym for f in alg]
    eq = model.eq
    if len(eq) != len(w):
        raise ValueError(f"unbalanced residuals {len(eq)} vs unknowns {len(w)}")
    if not eq and not getattr(model, "mixed", False):
        raise Unsupported("no continuous equations")
    stats = {
        "equations": len(eq),
        "candidate_states": len(xs),
        "static_pivots": 0,
        "constraint_differentiations": 0,
        "warnings": list(model.warnings),
    }
    J = ca.jacobian(vec(eq), vec(w))
    nb, rp, cp, rb, cb, *_ = J.sparsity().btf()
    stats["structural_rank"] = int(ca.sprank(J))
    stats["initial_square_blocks"] = [
        rb[k + 1] - rb[k]
        for k in range(nb)
        if rb[k + 1] - rb[k] == cb[k + 1] - cb[k] and rb[k + 1] - rb[k] > 1
    ]
    stats["jacobian_nonzeros"] = J.nnz()
    # Reduce differentiated constraints against previously recovered derivatives.
    solved = {}
    constraints = []
    extra = []
    dummy = []
    z = w
    for level in range(8):
        part, eq, z = eliminate(eq, z, stats)
        solved = {**subst_map(solved, part), **part}
        remaining = {s.name() for s in z}
        hidden = [i for i, e in enumerate(eq) if not symbols(e) & remaining]
        if not hidden:
            break
        for i in hidden:
            h = ca.simplify(eq[i])
            if not symbols(h) & {x.name() for x in xs}:
                raise ValueError(f"inconsistent or singular equation {str(h)[:100]}")
            if symbols(h) & {u.name() for u in us}:
                raise Unsupported("constraint requires input derivatives")
            constraints.append(h)
            if len(constraints) > len(xs):
                raise ValueError("too many state constraints")
            dh = ca.jtimes(h, vec(xs + [model.time]), vec(ds + [ca.SX(1)]))
            extra.append(dh)
            eq[i] = replace(dh, solved)
            stats["constraint_differentiations"] += 1
    else:
        raise Unsupported("index reduction depth")
    starts = {
        f.sym.name(): float(f.start) if ca.SX(f.start).is_constant() else 0.0
        for f in fields
    }
    stats["highest_differentiation_round"] = level
    if constraints:
        # Choose dependent coordinates from a normalized local Jacobian.
        from scipy.linalg import qr

        mat = ca.jacobian(vec(constraints), vec(xs))
        vars0 = [f.sym for f in fields] + [model.time]
        A = numeric(mat, vars0, [starts.get(x.name(), 0.0) for x in vars0])
        weights = np.array(
            [
                (0.001 if f.fixed else 1.0)
                * {"Always": 1e-5, "Prefer": 0.1, "Avoid": 10.0, "Never": 1e5}.get(
                    f.select, 1.0
                )
                for f in states
            ]
        )
        A = A * weights
        A = A / np.maximum(np.max(abs(A), axis=1, keepdims=True), 1e-30)
        if not np.isfinite(A).all() or np.linalg.matrix_rank(A) < len(constraints):
            raise ValueError(
                "singular constraint chart at start, supply consistent start guesses"
            )
        chosen = qr(A, pivoting=True, mode="economic")[2][: len(constraints)]
        dummy = [xs[i] for i in chosen]
        # Reintroduce position/velocity constraints at every RK stage.
        part, eq, z = eliminate(eq + constraints, z + dummy, stats)
        solved = {**subst_map(solved, part), **part}
        states = [f for i, f in enumerate(states) if i not in chosen]
        xs = [f.sym for f in states]
    if len(eq) != len(z):
        raise ValueError("nonsquare reduced equations")
    if len(z) > 192:
        raise Unsupported(f"implicit kernel order {len(z)} exceeds dense limit 192")
    if z and ca.sprank(ca.jacobian(vec(eq), vec(z))) < len(z):
        raise ValueError("structurally singular reduced system")
    observed = [
        f
        for f in fields
        if f.role not in ("parameter", "input")
        and f.sym.name() not in {s.name() for s in xs}
    ]
    dx = [model.der[x.name()] for x in xs]
    h = replace(vec(dx + [f.sym for f in observed]), solved)
    g = vec(eq)
    checks = replace(vec(model.assertions), solved)
    diagnostic = replace(vec(model.eq), solved)
    initial = list(model.init) + [
        f.sym - f.start
        for f in fields
        if f.fixed and f.role not in ("input", "parameter")
    ]
    init = replace(vec(initial), solved)
    par = [f.sym for f in model.free]
    initial_vars = xs + z + par
    point = np.array([starts.get(s.name(), 0.0) for s in initial_vars])
    u0 = [starts[u.name()] for u in us]
    known = {p.name(): (p, ca.SX(val)) for p, val in zip(us + [model.time], u0 + [0.0])}
    init_eq = replace(ca.vertcat(g, init), known)
    if not all(map(math.isfinite, point.tolist() + u0)):
        raise ValueError("invalid start values")
    ninit = init_eq.numel()
    if ninit:
        fn = ca.Function(
            "init",
            [vec(initial_vars)],
            [init_eq, ca.densify(ca.jacobian(init_eq, vec(initial_vars)))],
        )

        def calc(v):
            r, j = fn(ca.DM(v))
            return np.array(r).ravel(), np.array(j)

        r, j = calc(point)
        if not np.isfinite(r).all():
            raise ValueError("invalid initialization residual")
        if np.max(abs(r)) > 1e-11 and point.size:
            from scipy.optimize import least_squares

            scale = np.maximum(1.0, np.max(abs(j), axis=1))
            fit = least_squares(
                lambda a: calc(a)[0] / scale,
                point,
                jac=lambda a: calc(a)[1] / scale[:, None],
                xtol=1e-13,
                ftol=1e-13,
                gtol=1e-13,
                max_nfev=300,
            )
            point = fit.x
            r, j = calc(point)
        if np.max(abs(r)) > 2e-7:
            raise ValueError(f"inconsistent initialization, residual {max(abs(r)):.3g}")
        rank = int(np.linalg.matrix_rank(j)) if j.size else 0
    else:
        rank = 0
    if rank < len(initial_vars):
        stats["warnings"].append(
            f"Initialization uses start guesses for {len(initial_vars) - rank} free direction(s)."
        )
    original = vec(model.eq + extra)
    if par:
        mapping = {p.name(): (p, ca.SX(v)) for p, v in zip(par, point[-len(par) :])}
        h, g, checks, diagnostic, init = [
            replace(e, mapping) for e in (h, g, checks, diagnostic, init)
        ]
        original = replace(original, mapping)
        for f, v in zip(model.free, point[-len(par) :]):
            model.parameters[f.name] = float(v)
    q = vec(xs + us)
    if not z:
        # Preserve the original residuals for auditing even after compression.
        h = compress_affine(h, q)
    x0 = point[: len(xs)].tolist()
    z0 = point[len(xs) : len(xs) + len(z)].tolist()
    initpt = x0 + u0 + z0 + [0.0]
    initargs = xs + us + z + [model.time]
    if checks.numel() and numeric(checks, initargs, initpt).any():
        raise ValueError("assertion violated at initialization")
    if z:
        j = numeric(ca.jacobian(g, vec(z)), initargs, initpt)
        if np.linalg.matrix_rank(j) < len(z):
            raise ValueError("singular implicit Jacobian at initialization")
    err = numeric(diagnostic, initargs, initpt)
    if not np.all(np.isfinite(err)) or np.max(abs(err), initial=0.0) > 2e-6:
        raise ValueError("original DAE fails at initialization")
    stats.update(
        states=len(xs),
        inputs=len(us),
        reduced_implicit_order=len(z),
        state_names=[f.name for f in states],
        input_names=[f.name for f in inputs],
        observation_names=[f.name for f in observed],
        initial_max_residual=float(np.max(abs(err), initial=0.0)),
        parameters=model.parameters,
        initial_point=initpt,
        initial_time=0.0,
        residual_type=(
            "explicit"
            if not z
            else "linear"
            if ca.is_linear(g, vec(z))
            else "nonlinear"
        ),
    )
    calls = tuple(getattr(model, "native_calls", {}).values())
    if calls:
        stats["native_calls"] = [u.metadata for u in calls]
    return Program(
        states,
        inputs,
        observed,
        z,
        model.time,
        q,
        g,
        h,
        x0,
        u0,
        z0,
        stats,
        checks,
        diagnostic,
        init,
        original,
        w + dummy,
        dx,
        calls,
    )


def compress_affine(y, q):
    """Canonicalize long affine chains (e.g. sparse LTI networks) as y=Mq+b.
    Reject non-arithmetic opcodes, including guards with zero AD sensitivity.
    """
    if not q.numel() or y.numel() * q.numel() > 250000:
        return y
    allowed = {ca.OP_ADD, ca.OP_SUB, ca.OP_MUL, ca.OP_DIV, ca.OP_TWICE, ca.OP_NEG}
    seen = set()
    stack = ca.vertsplit(y)
    while stack:
        e = stack.pop()
        if e.element_hash() in seen:
            continue
        seen.add(e.element_hash())
        if e.is_symbolic() or e.is_constant():
            continue
        if e.op() not in allowed:
            return y
        if e.op() == ca.OP_MUL and not (
            e.dep(0).is_constant() or e.dep(1).is_constant()
        ):
            return y
        if e.op() == ca.OP_DIV and not e.dep(1).is_constant():
            return y
        stack.extend(e.dep(i) for i in range(e.n_dep()))
    if len(seen) < 80:
        return y
    J = ca.jacobian(y, q)
    b = ca.substitute(y, q, ca.SX.zeros(q.shape))
    if not J.is_constant() or not b.is_constant():
        return y
    return J @ q + b


def select_outputs(p, selection):
    """Drop unused algebraic observations before emitting kernels and AD."""
    from dataclasses import replace as new_program

    if selection is None:
        return p
    if "hybrid" in p.stats:
        raise Unsupported("output pruning disabled for hybrid models")
    requested = set(selection)
    states = {s.name for s in p.states}
    unavailable = requested - states - {s.name for s in p.observed}
    if unavailable:
        raise ValueError("unknown observations " + ", ".join(sorted(unavailable)))
    nx = len(p.states)
    indices = [i for i, v in enumerate(p.observed) if v.name in requested]
    observed = [p.observed[i] for i in indices]
    rows = list(range(nx)) + [i + nx for i in indices]
    if not rows:
        raise ValueError("no requested output")
    return new_program(
        p,
        h=p.h[rows],
        observed=observed,
        stats={
            **p.stats,
            "observation_names": [v.name for v in observed],
            "omitted_observations": len(p.observed) - len(observed),
        },
    )
