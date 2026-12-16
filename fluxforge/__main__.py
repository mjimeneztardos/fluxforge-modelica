"""Command line entry point."""

import argparse
import csv
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from . import __version__
from .compat import build_upstream
from .emit import build, export_symbolic, write_matrix
from .hybrid import graph_for
from .frontend import load
from .omflat import load_omc, scalar_listing
from .guards import verify_initial_starts
from .reduce import lower, select_outputs


def msl_file(msl, name):
    path = Path(msl).joinpath(*name.split("."))
    while path != Path(msl):
        if path.with_suffix(".mo").is_file():
            return path.with_suffix(".mo")
        if (path / "package.mo").is_file():
            return path / "package.mo"
        path = path.parent
    raise ValueError("model source not found in MSL checkout")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fluxforge",
        description="Hybrid Modelica to FMI 2 Model Exchange and Co-Simulation",
    )
    parser.add_argument("-V", "--version", action="version", version=__version__)
    ap = parser.add_subparsers(dest="command", required=True)
    for mode in ["build", "analyze"]:
        p = ap.add_parser(
            mode,
            help="Compile a model"
            if mode == "build"
            else "Inspect reduction and initial Jacobian",
        )
        p.add_argument(
            "source", nargs="?", type=Path, help="Modelica source, e.g. Motor.mo"
        )
        p.add_argument(
            "-m", "--model", help="fully qualified model name (default file stem)"
        )
        p.add_argument(
            "-L",
            "--library",
            action="append",
            default=[],
            type=Path,
            help="library directory or package.mo",
        )
        p.add_argument(
            "--msl",
            type=Path,
            help="MSL checkout containing Modelica, ModelicaServices and Complex.mo",
        )
        p.add_argument(
            "--external-dir",
            type=Path,
            help="Trust and execute pure external C from this directory during translation",
        )
        p.add_argument(
            "--allow-fd",
            action="store_true",
            help="Allow numerical derivatives for pure external C without derivative annotations",
        )
        p.add_argument(
            "--engine",
            choices=["native", "omc-flat"]
            + (["omc-cs", "omc"] if mode == "build" else []),
            default="native",
        )
        p.add_argument(
            "--observe",
            action="append",
            metavar="VARIABLE",
            help="keep only these observations, plus states and rates (repeatable)",
        )
        p.add_argument(
            "--check-starts",
            action="store_true",
            help="verify literal fixed starts against a separate OMC elaboration",
        )
        p.add_argument(
            "--omc", default="omc", help="OMC executable on PATH or absolute path"
        )
        p.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="PARAM=VALUE",
            help="specialize a numeric parameter via Rumoca",
        )
        p.add_argument("-o", "--out", type=Path, help="output FMU or analysis JSON")
        p.add_argument(
            "--symbolic",
            type=Path,
            help="directory for symbolic residual, reduced equations, A/B/C/D and layout",
        )
        p.add_argument(
            "--jacobian",
            type=Path,
            help="also write initial continuous Jacobian as CSV",
        )
        if mode == "build":
            p.add_argument(
                "--services",
                type=Path,
                help="OpenModelica-specific ModelicaServices/package.mo for --engine omc",
            )
            p.add_argument(
                "--interface",
                choices=["both", "cs", "me"],
                default=None,
                help="FMI 2 interface. Default is both for the native backend.",
            )
            p.add_argument(
                "--cache-dir",
                type=Path,
                help="private trusted DAE and C binary cache for self-contained source trees",
            )
            p.add_argument(
                "--strict", action="store_true", help="stop on translation warnings"
            )
            p.add_argument(
                "--max-step", type=float, help="max RK4 step in seconds (default 0.001)"
            )
            p.add_argument(
                "--kernel",
                choices=["auto", "classic", "stages"],
                default="auto",
                help="stage specialization, original RK4, or require specialization",
            )
            p.add_argument(
                "--batch",
                type=int,
                default=10,
                help="precompose constant affine steps in groups (1 disables)",
            )
            p.add_argument("--cc", help="C compiler executable")
            p.add_argument("-O", default="3", choices=list("0123s"))
            p.add_argument(
                "--sources", type=Path, help="also copy C sources into directory"
            )
    run = ap.add_parser("run", help="Run a trusted FMU using FMPy")
    run.add_argument("fmu", type=Path)
    run.add_argument(
        "--interface", choices=["me", "cs"], help="default to CS when available"
    )
    run.add_argument(
        "--rtol", type=float, default=1e-8, help="ME host relative tolerance"
    )
    run.add_argument("--stop", type=float, default=1.0)
    run.add_argument("--interval", type=float, default=0.01)
    run.add_argument("--signals", nargs="+")
    run.add_argument("-o", "--out", type=Path, default=Path("result.csv"))
    a = parser.parse_args(argv)
    if a.command == "run":
        if not (
            math.isfinite(a.stop)
            and math.isfinite(a.interval)
            and a.stop > 0
            and a.interval > 0
        ):
            parser.error("provide positive stop and interval")
        if a.stop / a.interval > 2000000:
            parser.error("too many output rows, increase interval")
        with zipfile.ZipFile(a.fmu) as z:
            native = "resources/reduction.json" in z.namelist()
        from fmpy import read_model_description

        md = read_model_description(str(a.fmu))
        selected = a.interface or ("cs" if md.coSimulation else "me")
        if (selected == "me" and md.modelExchange is None) or (
            selected == "cs" and md.coSimulation is None
        ):
            parser.error("FMU does not provide requested interface")
        if a.signals and set(a.signals) - {v.name for v in md.modelVariables}:
            parser.error("unknown requested output")
        if not math.isfinite(a.rtol) or a.rtol <= 0:
            parser.error("invalid tolerance")
        if native and selected == "cs":
            from .runner import sample

            ts = np.arange(0, a.stop, a.interval)
            names, values = sample(a.fmu, np.append(ts[ts < a.stop], a.stop), a.signals)
        else:
            import fmpy

            data = fmpy.simulate_fmu(
                str(a.fmu),
                stop_time=a.stop,
                output_interval=a.interval,
                output=a.signals,
                fmi_type="ModelExchange" if selected == "me" else "CoSimulation",
                relative_tolerance=a.rtol,
            )
            if not len(data) or abs(data["time"][-1] - a.stop) > 1e-9 * max(
                1.0, a.stop
            ):
                raise ValueError("simulation did not reach requested stop time")
            names = data.dtype.names
            if any(
                not np.isfinite(data[n]).all()
                for n in names
                if data[n].dtype.kind == "f"
            ):
                raise ValueError("nonfinite output")
            values = data.tolist()
        with a.out.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(names)
            writer.writerows(values)
        print(f"{a.out} ({len(values)} rows)")
        return
    t0 = time.perf_counter()
    model = a.model or (a.source.stem if a.source else None)
    if not model:
        parser.error("supply a .mo source or --model")
    if a.source and not a.source.is_file():
        parser.error("source not found")
    libs = list(a.library)
    if a.msl and model.startswith(("ModelicaTest.", "ModelicaTestOverdetermined.")):
        for pkg in ["ModelicaTest", "ModelicaTestOverdetermined.mo"]:
            root = a.msl / pkg
            if root not in libs and root.exists():
                libs.append(root)
    if a.check_starts and (a.engine != "native" or a.set):
        parser.error("--check-starts requires native elaboration without --set")
    if a.engine != "native":
        if a.source:
            libs.append(a.source)
        if a.set:
            parser.error("--set requires --engine native")
    if getattr(a, "services", None) and (
        a.engine not in ("omc", "omc-cs") or not a.msl
    ):
        parser.error("--services requires --engine omc and --msl")
    if a.engine in ("omc-cs", "omc"):
        interface = a.interface or ("cs" if a.engine == "omc-cs" else "both")
        if a.engine == "omc-cs" and interface != "cs":
            parser.error("use --engine omc for ME or dual export")
        if (
            a.observe
            or a.strict
            or a.cache_dir
            or a.max_step is not None
            or a.symbolic
            or a.jacobian
            or a.cc
            or a.sources
            or a.O != "3"
            or a.kernel != "auto"
            or a.batch != 10
        ):
            parser.error("native compiler options unavailable for upstream OMC")
        print(
            "Using the optional OpenModelica backend. FluxForge reduction, RK4 and Jacobian export are disabled."
        )
        print(
            build_upstream(
                model,
                a.msl,
                libs,
                a.omc,
                a.out or model + ".fmu",
                interface,
                a.services,
            )
        )
        return
    if a.engine == "omc-flat":
        d = load_omc(model, a.msl, libs, a.omc)
    else:
        if not a.source and not a.msl:
            parser.error("provide a source or --msl")
        params = {k: float(v) for k, v in (s.split("=", 1) for s in a.set)}
        if any(not math.isfinite(x) for x in params.values()):
            raise ValueError("invalid override")
        source = a.source or msl_file(a.msl, model)
        if a.command == "build" and a.cache_dir:
            from .cache import load_cached

            d, cache_state = load_cached(
                source, model, a.msl, libs, params, a.cache_dir
            )
            print("DAE cache", cache_state)
        else:
            d = load(source, model, a.msl, libs, params)
    d["ff_msl"] = str(Path(a.msl).resolve()) if a.msl else None
    if a.allow_fd and not a.external_dir:
        parser.error("--allow-fd requires --external-dir")
    d.update(
        ff_external_dir=str(a.external_dir.resolve()) if a.external_dir else None,
        ff_allow_fd=a.allow_fd,
    )
    g = graph_for(d)
    if a.check_starts:
        verify_initial_starts(
            g,
            scalar_listing(
                model, a.msl, libs + ([a.source] if a.source else []), a.omc
            ),
        )
    t1 = time.perf_counter()
    prog = select_outputs(lower(g), a.observe)
    if a.command == "build" and a.strict and prog.stats["warnings"]:
        raise ValueError("strict translation: " + " ".join(prog.stats["warnings"]))
    t2 = time.perf_counter()
    s = prog.stats
    s.update(frontend=a.engine, model=model)
    if a.symbolic:
        export_symbolic(prog, g, a.symbolic)
    if a.jacobian:
        write_matrix(prog, a.jacobian)
    if a.command == "analyze":
        txt = json.dumps(s, indent=2, allow_nan=False) + "\n"
        if a.out:
            a.out.write_text(txt)
        else:
            print(txt, end="")
    else:
        name = build(
            prog,
            model,
            a.out or model + ".fmu",
            a.max_step if a.max_step is not None else 0.001,
            a.cc,
            a.O,
            a.sources,
            a.kernel,
            a.batch,
            a.symbolic,
            interface=a.interface or "both",
            cache_dir=a.cache_dir,
            strict=a.strict,
        )
        print(
            f"{name}\n{s['equations']} equations, {s['candidate_states']} candidate states -> {s['states']} independent states, {len(prog.z)} implicit unknowns"
        )
        print(
            f"Elaboration {t1 - t0:.3f}s, reduction {t2 - t1:.3f}s, C and archive {time.perf_counter() - t2:.3f}s"
        )
        print(
            "FMI",
            s["interface"],
            "C cache",
            s["c_cache"],
            "integration",
            s["integration"],
        )
        for warning in s["warnings"]:
            print("Warning:", warning, file=sys.stderr)


def cli():
    try:
        main()
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        ArithmeticError,
        ImportError,
        zipfile.BadZipFile,
    ) as e:
        print("FluxForge:", str(e)[:1600], file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli())
