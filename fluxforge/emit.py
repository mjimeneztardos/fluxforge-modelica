"""Specialize a reduced program to a standalone C99 FMI 2 co-simulation unit."""

import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
from .cache import compile_unit
from .hybrid import defines
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import casadi as ca
import numpy as np

from .frontend import vec
from .inline import specialize
from .reduce import numeric

ROOT = Path(__file__).resolve().parent


def event_surfaces(p):
    """Collect smooth real guard differences for an external ME integrator.
    Pulse controls are scheduled separately and are never continuous roots.
    """
    seen = set()
    found = []
    stack = ca.vertsplit(
        ca.vertcat(p.h, p.g, p.checks, getattr(p, "event_triggers", ca.SX.zeros(0, 1)))
    )
    while stack:
        node = stack.pop()
        if node.element_hash() in seen:
            continue
        seen.add(node.element_hash())
        if node.op() in (ca.OP_LE, ca.OP_LT):
            surface = node.dep(0) - node.dep(1)
            if hasattr(p, "event_control") and ca.depends_on(surface, p.event_control):
                continue
            if not surface.is_constant() and not any(
                ca.is_equal(surface, x, 6) or ca.is_equal(-surface, x, 6) for x in found
            ):
                found.append(surface)
        stack.extend(node.dep(i) for i in range(node.n_dep()))
    return vec(found)


def kernel(p, dest, step, mode, batch, symbolic=None, interface="cs"):
    """Differentiate the original reduced equations, including all tear variables."""
    z = vec(p.z)
    q, t, g, h = p.q, p.t, p.g, p.h
    nx = len(p.states)
    nz = len(p.z)
    args = [t, q, z]
    cg = ca.CodeGenerator("equations.c", {"with_header": False})
    workspace = [0, 0, 0, 0]
    if symbolic and p.native_calls:
        raise ValueError(
            "native calls require linked C. Use FMI derivatives or --jacobian instead of --symbolic"
        )

    def emit(name, expr, extra=()):
        fun = ca.Function(name, args + list(extra), [ca.densify(expr)], {"cse": True})
        cg.add(fun)
        if p.native_calls:
            workspace[:] = map(
                max, workspace, [fun.sz_arg(), fun.sz_res(), fun.sz_iw(), fun.sz_w()]
            )
        return fun.n_instructions()

    if "hybrid" in p.stats:
        # Affine composition is safe between scheduled clocks only when
        # no state-, input-, algebraic- or time-dependent edge can be skipped.
        scheduled = not ca.depends_on(p.event_triggers, ca.vertcat(t, q, z))
        if interface == "me":
            update = group = guard = None
            p.stats["integration"] = {"method": "host", "batch": 1}
        else:
            update, group, guard = specialize(p, step, mode, batch if scheduled else 1)
        p.stats["integration"].update(event_handling=True, scheduled_only=scheduled)
        emit("ff_triggers", p.event_triggers, [p.event_control])
        emit("ff_assign", p.event_values, [p.event_control])
        emit("ff_deadlines", p.event_deadlines)
    elif interface == "me":
        update = group = guard = None
        p.stats["integration"] = {"method": "host", "batch": 1}
    else:
        update, group, guard = specialize(p, step, mode, batch)
    if symbolic:
        folder = Path(symbolic)
        folder.mkdir(exist_ok=True, parents=True)
        maps = {}
        for label, expr, count in [("rk4", update, 1), ("composed", group, batch)]:
            if expr is None:
                continue
            allowed = guard if label == "composed" else ca.SX(1)
            J = ca.jacobian(expr, q)
            f = ca.Function(
                label,
                [t, q],
                [expr, J[:, :nx], J[:, nx:], allowed],
                ["t", "q"],
                ["x_next", "Ad", "Bd", "valid"],
                {"cse": True},
            )
            f.save(str(folder / (label + ".casadi")))
            maps[label] = {"step": step, "steps": count, "duration": step * count}
        (folder / "discrete.json").write_text(json.dumps(maps, indent=2) + "\n")
    if update is not None:
        p.stats["integration"]["instructions"] = emit("ff_advance", update)
    if group is not None:
        if not guard.is_constant():
            emit("ff_group_ok", guard)
        p.stats["integration"]["guarded"] = not guard.is_constant()
        p.stats["integration"]["group_instructions"] = emit("ff_group", group)
    p.stats["rhs_instructions"] = emit("ff_rhs", h[:nx])
    emit("ff_values", h)
    events = event_surfaces(p) if interface != "cs" else ca.SX.zeros(0, 1)
    p.stats["event_indicators"] = events.numel()
    if events.numel():
        emit("ff_events", events)
    emit("ff_test", p.checks)
    emit("ff_audit", p.diagnostic)
    emit("ff_initial", p.init_residual)
    Jz = ca.jacobian(g, z)
    emit("ff_g", g)
    emit("ff_jz", Jz.T)
    dq = ca.SX.sym("dq", q.numel())
    dz = ca.SX.sym("dz", nz)
    emit("ff_gdir", ca.jtimes(g, q, dq), [dq])
    emit("ff_hdir", ca.jtimes(h, q, dq) + ca.jtimes(h, z, dz), [dq, dz])
    cg.generate(str(dest) + os.sep)
    if p.native_calls:
        if sum(workspace) > 65536:
            raise ValueError("native call workspace too large")
        p.stats["call_workspace"] = workspace


def jacobian(p):
    z = vec(p.z)
    inputs = ca.vertsplit(p.q) + p.z + [p.t]
    pt = p.x0 + p.u0 + p.z0 + [0.0]

    def jac(val, var):
        return numeric(ca.jacobian(val, var), inputs, pt)

    M = jac(p.h, p.q)
    if p.z:
        M -= jac(p.h, z) @ np.linalg.solve(jac(p.g, z), jac(p.g, p.q))
    if not np.all(np.isfinite(M)):
        raise ValueError("initial Jacobian is not finite")
    return M


def names(p):
    xs = [x.name for x in p.states]
    return (
        xs + [u.name for u in p.inputs],
        ["der(" + name + ")" for name in xs] + [a.name for a in p.observed],
    )


def write_matrix(p, where):
    cols, rows = names(p)
    mat = jacobian(p)
    with open(where, "w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["row"] + cols)
        for row, values in zip(rows, mat):
            out.writerow([row] + values.tolist())


def describe(p, model, identifier, guid, step, folder, interface):
    root = ET.Element(
        "fmiModelDescription",
        fmiVersion="2.0",
        modelName=model,
        guid=guid,
        generationTool="FluxForge 0.6.0",
        variableNamingConvention="flat",
        numberOfEventIndicators=str(p.stats["event_indicators"]),
    )
    common = dict(
        modelIdentifier=identifier,
        providesDirectionalDerivative="true",
        canGetAndSetFMUstate="true",
    )
    if interface in ("me", "both"):
        me = ET.SubElement(
            root, "ModelExchange", completedIntegratorStepNotNeeded="true", **common
        )
        ET.SubElement(ET.SubElement(me, "SourceFiles"), "File", name="runtime.c")
    if interface in ("cs", "both"):
        cs = ET.SubElement(
            root,
            "CoSimulation",
            canHandleVariableCommunicationStepSize="true",
            **common,
        )
        ET.SubElement(ET.SubElement(cs, "SourceFiles"), "File", name="runtime.c")
    from .native_calls import link_units

    units = link_units(p)
    for interface_node in root.findall("./*"):
        files = interface_node.find("SourceFiles")
        if files is None:
            continue
        if any(u.endswith(".a") for u in units):
            # This FMU requires a platform-specific link step.
            interface_node.remove(files)
        else:
            for unit in units:
                ET.SubElement(files, "File", name=unit)
    enums = p.stats.get("hybrid", {}).get("enums", {})
    if enums:
        definitions = ET.SubElement(root, "TypeDefinitions")
        seen = {}
        for decl in enums.values():
            name = decl["name"]
            if name in seen:
                if seen[name] != decl:
                    raise ValueError("conflicting enumeration " + name)
                continue
            seen[name] = decl
            enum = ET.SubElement(
                ET.SubElement(definitions, "SimpleType", name=name), "Enumeration"
            )
            for i, item in enumerate(decl["literals"], 1):
                ET.SubElement(enum, "Item", name=item, value=str(i))
    ET.SubElement(
        root, "DefaultExperiment", startTime="0", stopTime="1", stepSize=str(step)
    )
    variables = ET.SubElement(root, "ModelVariables")
    ms = ET.SubElement(root, "ModelStructure")
    outs = ET.SubElement(ms, "Outputs")
    initial = []
    cols, rows = names(p)
    if len(set(cols + rows)) != len(cols + rows):
        raise ValueError("duplicate FMI name")
    for j, n in enumerate(cols + rows):
        inp = len(p.states) <= j < len(cols)
        hybrid = p.stats.get("hybrid", {})
        kind = hybrid.get("types", {}).get(n, "Real")
        held = n in hybrid.get("held", [])
        inp = inp and not held
        info = {
            "name": n,
            "valueReference": str(j),
            "causality": "input" if inp else "output",
            "variability": "discrete" if n in hybrid.get("types", {}) else "continuous",
        }
        if not inp:
            info["initial"] = "exact" if j < len(cols) else "calculated"
            ET.SubElement(outs, "Unknown", index=str(j + 1))
            if j >= len(cols):
                initial.append(j + 1)
        real = ET.SubElement(ET.SubElement(variables, "ScalarVariable", info), kind)
        if kind == "Enumeration":
            real.set("declaredType", enums[n]["name"])
        if j < len(cols):
            value = (p.x0 + p.u0)[j]
            if kind == "Enumeration" and not (1 <= value <= len(enums[n]["literals"])):
                raise ValueError("invalid enumeration start")
            if kind == "Boolean" and value not in (0.0, 1.0):
                raise ValueError("invalid Boolean start")
            if kind in ("Integer", "Enumeration") and (
                not value.is_integer() or not -2147483648 <= value <= 2147483647
            ):
                raise ValueError("invalid Integer start")
            real.set(
                "start",
                str(bool(value)).lower()
                if kind == "Boolean"
                else str(int(value))
                if kind in ("Integer", "Enumeration")
                else str(value),
            )
        if interface != "cs" and len(cols) <= j < len(cols) + len(p.states):
            real.set("derivative", str(j - len(cols) + 1))
    if interface != "cs" and p.states:
        deriv = ET.SubElement(ms, "Derivatives")
        for i in range(len(p.states)):
            ET.SubElement(deriv, "Unknown", index=str(len(cols) + i + 1))
    if initial:
        unk = ET.SubElement(ms, "InitialUnknowns")
        for i in initial:
            ET.SubElement(unk, "Unknown", index=str(i))
    ET.indent(root)
    ET.ElementTree(root).write(
        folder / "modelDescription.xml", encoding="utf-8", xml_declaration=True
    )


def build(
    p,
    model,
    target,
    step=0.001,
    cc=None,
    opt="3",
    sources=None,
    mode="auto",
    batch=10,
    symbolic=None,
    interface="cs",
    cache_dir=None,
    strict=False,
):
    if interface not in ("me", "cs", "both"):
        raise ValueError("interface must be me, cs or both")
    if interface == "me" and (mode != "auto" or batch != 10):
        raise ValueError("the importer owns integration for Model Exchange")
    if strict and p.stats["warnings"]:
        raise ValueError("strict translation: " + " ".join(p.stats["warnings"]))
    p.stats.pop("c_cache", None)
    p.stats["interface"] = interface
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("max-step must be positive")
    if opt not in ("0", "1", "2", "3", "s"):
        raise ValueError("invalid optimization")
    compiler = cc or os.environ.get("CC") or "cc"
    if sys.platform == "linux" and platform.machine() == "x86_64":
        plat, ext, flags = "linux64", ".so", ["-shared", "-fPIC"]
    elif sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64"):
        plat, ext, flags = "win64", ".dll", ["-shared"]
    elif sys.platform == "darwin" and platform.machine() == "x86_64":
        plat, ext, flags = "darwin64", ".dylib", ["-dynamiclib", "-fPIC"]
    else:
        raise ValueError("use x86-64 Linux, Windows with MinGW, or Intel macOS")
    ident = "ff_" + re.sub("[^A-Za-z0-9_]", "_", model)[-95:]
    with tempfile.TemporaryDirectory(prefix="forge-", dir=target.parent) as tmp:
        base = Path(tmp)
        pkg = base / "unit"
        src = pkg / "sources"
        res = pkg / "resources"
        binpath = pkg / "binaries" / plat
        for d in [src, res, binpath]:
            d.mkdir(parents=True)
        for f in (ROOT / "include").glob("*.h"):
            shutil.copyfile(f, src / f.name)
        shutil.copyfile(ROOT / "runtime.c", src / "runtime.c")
        from .native_calls import stage_sources

        units = stage_sources(p, src)
        kernel(p, src, step, mode, batch, symbolic, interface)
        p.stats.update(model=model, platform=plat, max_step=step, ident=ident)
        info = json.dumps(p.stats, sort_keys=True, indent=2, allow_nan=False)
        (res / "reduction.json").write_text(info)
        write_matrix(p, res / "jacobian.csv")
        digest = hashlib.sha256(
            info.encode()
            + (src / "equations.c").read_bytes()
            + (src / "runtime.c").read_bytes()
        )
        guid = "{" + str(uuid.UUID(bytes=digest.digest()[:16], version=4)) + "}"
        describe(p, model, ident, guid, step, pkg, interface)

        def vals(seq):
            return ",".join(format(float(v), ".17g") for v in seq) or "0."

        (src / "config.h").write_text(f'''{defines(p, sum(names(p), []))}
#define FF_ME {int(interface != "cs")}
#define FF_CS {int(interface != "me")}
#define NE {p.stats["event_indicators"]}
#define NX {len(p.states)}
#define NQ {p.q.numel()}
#define NZ {len(p.z)}
#define NH {p.h.numel()}
#define NC {p.checks.numel()}
#define NR {p.diagnostic.numel()}
#define NI {p.init_residual.numel()}
#define SCHEDULED_ONLY {int(p.stats["integration"].get("scheduled_only", False))}
#define FUSED {int(p.stats["integration"]["method"] in ("fused", "affine"))}
#define GROUP {p.stats["integration"]["batch"]}
#define GUARDED {int(p.stats["integration"].get("guarded", False))}
#define HMAX {step:.17g}
#define FF_GUID "{guid}"
#define Q_INIT {{ {vals(p.x0 + p.u0)} }}
#define Z_INIT {{ {vals(p.z0)} }}
''')
        if p.native_calls:
            with (src / "config.h").open("a") as f:
                for key, count in zip(
                    ("ARG", "RES", "IW", "W"), p.stats["call_workspace"]
                ):
                    f.write(f"#define FF_CALL_{key} {max(1, count)}\n")
        cmd = [
            compiler,
            "-std=c99",
            "-O" + opt,
            *flags,
            "-fno-math-errno",
            "-fvisibility=hidden",
            "runtime.c",
            *units,
            "-o",
            str(binpath / (ident + ext)),
            "-lm",
        ]
        p.stats["c_cache"] = compile_unit(cmd, src, binpath / (ident + ext), cache_dir)
        if sources:
            shutil.copytree(src, sources, dirs_exist_ok=True)
        with zipfile.ZipFile(base / "a.fmu", "w", zipfile.ZIP_DEFLATED) as out:
            for f in sorted(pkg.rglob("*")):
                if f.is_file():
                    item = zipfile.ZipInfo(f.relative_to(pkg).as_posix())
                    item.compress_type = zipfile.ZIP_DEFLATED
                    item.external_attr = 0o100644 << 16
                    out.writestr(item, f.read_bytes())
        os.replace(base / "a.fmu", target)
    return target


def export_symbolic(p, graph, folder):
    """Reusable AD functions for the full residual and reduced linearization."""
    if p.native_calls:
        raise ValueError(
            "portable symbolic export unavailable with linked C. Use FMI directional derivatives or --jacobian"
        )
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    xs = [f for f in graph.fields if f.role == "state"]
    alg = [f for f in graph.fields if f.role in ("algebraic", "output")]
    raw_x = vec([f.sym for f in xs])
    raw_dx = vec([graph.der[f.sym.name()] for f in xs])
    raw_u = vec([f.sym for f in p.inputs])
    raw_z = vec([f.sym for f in alg])
    F = vec(graph.eq)
    if graph.free:
        values = [graph.parameters[f.name] for f in graph.free]
        F = ca.substitute(F, vec([f.sym for f in graph.free]), ca.SX(values))
    original = ca.Function(
        "residual",
        [p.t, raw_x, raw_dx, raw_z, raw_u],
        [F] + [ca.jacobian(F, v) for v in [raw_x, raw_dx, raw_z, raw_u]],
        ["t", "x", "xdot", "z", "u"],
        ["F", "Fx", "Fxdot", "Fz", "Fu"],
        {"cse": True},
    )
    original.save(str(folder / "residual.casadi"))
    z = vec(p.z)
    hq = ca.jacobian(p.h, p.q)
    gz = ca.jacobian(p.g, z)
    gq = ca.jacobian(p.g, p.q)
    hz = ca.jacobian(p.h, z)
    reduced = ca.Function(
        "reduced",
        [p.t, p.q, z],
        [p.h, p.g, hq, hz, gq, gz],
        ["t", "q", "z"],
        ["h", "g", "hq", "hz", "gq", "gz"],
        {"cse": True},
    )
    reduced.save(str(folder / "reduced.casadi"))
    # Keep the implicit solve as a linear algebra primitive in the saved graph.
    t1 = ca.MX.sym("t")
    q1 = ca.MX.sym("q", p.q.numel())
    z1 = ca.MX.sym("z", len(p.z))
    h, g, hq, hz, gq, gz = reduced(t1, q1, z1)
    J = hq - hz @ ca.solve(gz, gq) if p.z else hq
    nx = len(p.states)
    lin = ca.Function(
        "linearize",
        [t1, q1, z1],
        [J[:nx, :nx], J[:nx, nx:], J[nx:, :nx], J[nx:, nx:], g],
        ["t", "q", "z"],
        ["A", "B", "C", "D", "residual"],
    )
    lin.save(str(folder / "linearize.casadi"))
    ids = {f.sym.name(): f.name for f in graph.fields}
    ids.update({graph.der[f.sym.name()].name(): "der(" + f.name + ")" for f in xs})
    ids.update(p.stats.get("promoted_rates", {}))
    metadata = {
        "raw_states": [f.name for f in xs],
        "raw_algebraics": [f.name for f in alg],
        "q": names(p)[0],
        "h": names(p)[1],
        "z": [ids[s.name()] for s in p.z],
        "q0": p.x0 + p.u0,
        "z0": p.z0,
        "t0": 0,
        "nx": nx,
        "inputs": [f.name for f in p.inputs],
    }
    (folder / "layout.json").write_text(json.dumps(metadata, indent=2) + "\n")
