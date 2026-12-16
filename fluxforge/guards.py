"""Conservative proofs for constants in scalar OpenModelica listings."""

import re
import math
import operator

NAME = r"[A-Za-z_$][\w$]*(?:\[\d+(?:,\s*\d+)*\])?(?:\.[A-Za-z_$][\w$]*(?:\[\d+(?:,\s*\d+)*\])?)*"
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
ATOM = f"(?:{NUMBER}|{NAME})"
comparison = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def prove_initial_aliases(lines):
    """Identify contradictory equalities even before translating other variables.
    Only unconditional, scalar equations and proven active branches participate.
    """
    if "initial equation" not in lines or "equation" not in lines:
        return
    a = lines.index("initial equation")
    b = lines.index("equation")
    if a >= b:
        return
    known = {}

    def value(term):
        return float(term) if re.fullmatch(NUMBER, term) else known.get(term)

    for ln in lines[:a]:
        m = re.fullmatch(
            r"  (?:protected )?(?:final )?Real ("
            + NAME
            + r")(?:\([^;]*\))? = ("
            + NUMBER
            + r')(?: "(?:[^"\\]|\\.)*")?;',
            ln,
        )
        if m:
            known[m[1]] = float(m[2])
    direct = []
    conditions = []
    active = None
    for ln in lines[a + 1 :]:
        if ln in ("algorithm", "initial algorithm"):
            break
        if ln.startswith("  if "):
            m = re.fullmatch(r"  if (" + NAME + r") then", ln)
            active = m[1] if m else None
        if ln.startswith(("  else", "  end ", "  when ", "  for ")):
            active = None
        m = re.fullmatch(
            r"  (" + NAME + r") = (" + ATOM + r") (<=|>=|<|>) (" + ATOM + r");", ln
        )
        if m:
            conditions.append(m.groups())
        m = re.fullmatch(r"(  |    )(" + NAME + r") = (" + ATOM + r");", ln)
        if m and (m[1] == "  " or active):
            direct.append((m[2], m[3], None if m[1] == "  " else active))
    for _ in range(24):
        old = len(known)
        for dst, left, op, right in conditions:
            x, y = value(left), value(right)
            if x is not None and y is not None:
                known[dst] = comparison[op](x, y)
        for left, right, guard in direct:
            if guard and known.get(guard) is not True:
                continue
            x, y = value(left), value(right)
            if x is None and y is not None:
                known[left] = y
            if y is None and x is not None:
                known[right] = x
            if (
                x is not None
                and y is not None
                and not math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-13)
            ):
                raise ValueError(
                    f"inconsistent initialization: {left}={x}, {right}={y} must be equal"
                )
        if len(known) == old:
            break


def verify_initial_starts(graph, flat):
    """Reject disagreement on literal, fixed Real starts shared by two frontends."""
    if not re.search(r"^class ", flat, re.M):
        raise ValueError("initialization cross-check needs a scalar listing")
    fields = {f.name.replace(" ", ""): f for f in graph.fields}
    decl = re.compile(
        r"^\s*(?:(?:final|protected|public|output|input) )*Real ("
        + NAME
        + r")\(([^;]*)\)(?: \".*\")?;",
        re.M,
    )
    for m in decl.finditer(flat):
        attr = m[2]
        if not re.search(r"(?:^|,\s*)fixed\s*=\s*true\b", attr):
            continue
        x = re.search(r"(?:^|,\s*)start\s*=\s*(" + NUMBER + r")(?=,|$)", attr)
        if not x:
            continue
        f = fields.get(m[1].replace(" ", ""))
        if not f or f.role in ("input", "parameter"):
            continue
        try:
            value = float(f.start)
        except (RuntimeError, ValueError, TypeError):
            value = math.nan
        if not f.fixed or not math.isclose(
            value, float(x[1]), rel_tol=1e-13, abs_tol=1e-14
        ):
            raise ValueError(
                f"fixed start mismatch for {f.name} (native {value}, scalar listing {x[1]})"
            )
