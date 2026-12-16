"""Compile affine systems with piecewise constant or sinusoidal source terms.

Represent b(t) as sums of gated Re(c exp(i omega t)). Compose the affine
recurrence by complex rotation of its coefficients. A branch that could
change inside the group forces the ordinary one-step specialization.
"""

import cmath

import casadi as ca
import numpy as np


class Ineligible(Exception):
    pass


def harmonic_group(M, b, q, t, batch, h, affine):
    nx = b.numel()
    n = q.numel()
    if nx > 64 or n > 128 or batch > 128 or not M.is_constant():
        return None, None
    guards = []
    memo = {}

    def gate(cond):
        test = cond
        while test.op() == ca.OP_NOT:
            test = test.dep(0)
        if test.op() not in (ca.OP_LT, ca.OP_LE):
            raise Ineligible
        if not all(affine(test.dep(k), t) for k in (0, 1)):
            raise Ineligible
        for j, existing in enumerate(guards):
            if ca.is_equal(cond, existing, 100):
                return j
        guards.append(cond)
        if len(guards) > 12:
            raise Ineligible
        return len(guards) - 1

    def scaled(d, a):
        return {k: c * a for k, c in d.items()}

    def terms(e):
        key = e.element_hash()
        if key in memo:
            return memo[key]
        op = e.op()
        if e.is_constant():
            r = {(None, 0.0): complex(float(e))}
        elif op in (ca.OP_ADD, ca.OP_SUB):
            r = terms(e.dep(0)).copy()
            for k, c in terms(e.dep(1)).items():
                r[k] = r.get(k, 0.0) + (c if op == ca.OP_ADD else -c)
        elif op in (ca.OP_NEG, ca.OP_TWICE):
            r = scaled(terms(e.dep(0)), -1.0 if op == ca.OP_NEG else 2.0)
        elif op == ca.OP_MUL and e.dep(0).is_constant():
            r = scaled(terms(e.dep(1)), float(e.dep(0)))
        elif op in (ca.OP_DIV, ca.OP_MUL) and e.dep(1).is_constant():
            d = float(e.dep(1))
            r = scaled(terms(e.dep(0)), 1.0 / d if op == ca.OP_DIV else d)
        elif op in (ca.OP_COS, ca.OP_SIN) and affine(e.dep(0), t):
            phase = e.dep(0)
            freq = float(ca.jacobian(phase, t))
            offset = float(ca.substitute(phase, t, ca.SX(0)))
            r = {(None, freq): cmath.exp(1j * offset) * (1 if op == ca.OP_COS else -1j)}
        elif op == ca.OP_IF_ELSE_ZERO:
            g = gate(e.dep(0))
            r = {}
            for (old, f), c in terms(e.dep(1)).items():
                if old is not None:
                    raise Ineligible
                r[g, f] = c
        else:
            raise Ineligible
        memo[key] = r
        return r

    try:
        coeff = {}
        for i, bi in enumerate(ca.vertsplit(b)):
            for k, z in terms(bi).items():
                if k not in coeff:
                    coeff[k] = np.zeros(nx, dtype=complex)
                coeff[k][i] = z
        if len(coeff) > 24:
            return None, None
        U = np.eye(n)
        U[:nx] = np.array(ca.DM(M))
        with np.errstate(over="raise", invalid="raise"):
            P = np.linalg.matrix_power(U, batch)[:nx]
            if np.max(abs(P)) > 1e8:
                return None, None
            result = ca.SX(ca.sparsify(ca.DM(P))) @ q
            for (gate_id, freq), v in coeff.items():
                z = np.zeros_like(v)
                for j in range(batch):
                    z = U[:nx, :nx] @ z + v * cmath.exp(1j * (freq * j * h))
                term = ca.SX(z.real) * ca.cos(freq * t) - ca.SX(z.imag) * ca.sin(
                    freq * t
                )
                if gate_id is not None:
                    term = ca.if_else(guards[gate_id], term, 0.0)
                result += term
        allowed = ca.SX(1)
        for guard in guards:
            end = ca.substitute(guard, t, t + (batch - 1) * h)
            allowed = ca.logic_and(allowed, guard == end)
        return result, allowed
    except (Ineligible, ArithmeticError, RuntimeError, ValueError, RecursionError):
        return None, None
