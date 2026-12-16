"""Optional upstream OMC/CVODE route for models outside the native subset."""

import hashlib
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .omflat import CLASS, commands, quote


def build_upstream(name, msl, libs, exe, target, interface="cs", services=None):
    if interface not in ("me", "cs", "both"):
        raise ValueError("unknown FMI interface")
    kind = "me_cs" if interface == "both" else interface
    if not re.fullmatch(CLASS, name):
        raise ValueError("invalid model name")
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    ident = "upstream_" + hashlib.sha256(name.encode()).hexdigest()[:20]
    loads = commands(msl, libs)[1:]
    if services is not None:
        if not msl or not Path(services).is_file():
            raise ValueError("services requires --msl and a package.mo file")
        loads[1] = "loadFile(" + quote(services) + ");"
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        folder = Path(d)
        lines = [
            'setCompiler("gcc");',
            'setCXXCompiler("g++");',
            'setCommandLineOptions("-n=1 --fmiFlags=s:cvode --fmiSources=false");',
            *loads,
            f'buildModelFMU({name},version="2.0",fmuType="{kind}",fileNamePrefix="{ident}",platforms={{"static"}},includeResources=true);',
            "getErrorString();",
        ]
        (folder / "build.mos").write_text("\n".join(lines))
        result = subprocess.run(
            [exe, "build.mos"], cwd=d, capture_output=True, text=True, timeout=420
        )
        path = folder / (ident + ".fmu")
        if result.returncode or not path.is_file():
            raise RuntimeError(
                "OpenModelica export failed: " + (result.stdout + result.stderr)[-1800:]
            )
        with zipfile.ZipFile(path) as f:
            if f.testzip() or "modelDescription.xml" not in f.namelist():
                raise ValueError("invalid OMC archive")
        make_archive(path, target)
    return target


def normalize_description(raw):
    """OMC exports structured names outside the FMI grammar. Only restore
    a missing approximate start if an alias of the same type, unit and
    value reference has a single unambiguous approximate start value."""
    from lxml import etree as et

    raw = raw.replace(
        b'variableNamingConvention="structured"', b'variableNamingConvention="flat"'
    )
    if b'initial="approx"' not in raw:
        return raw
    root = et.fromstring(
        raw, parser=et.XMLParser(resolve_entities=False, no_network=True)
    )
    variables = root.find("ModelVariables")

    def key(var):
        return (var[0].tag, var.get("valueReference"), var[0].get("unit"))

    starts = {}
    missing = []
    for v in variables:
        if v.get("initial") != "approx" or v[0].tag != "Real":
            continue
        if v[0].get("start") is None:
            missing.append(v)
        else:
            starts.setdefault(key(v), set()).add(v[0].get("start"))
    changed = False
    for v in missing:
        values = starts.get(key(v), set())
        if len(values) == 1:
            v[0].set("start", next(iter(values)))
            changed = True
    return et.tostring(root, encoding="utf-8", xml_declaration=True) if changed else raw


def make_archive(src, dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        pending = Path(temp) / "export.fmu"
        with (
            zipfile.ZipFile(src) as z,
            zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as w,
        ):
            for item in z.infolist():
                b = z.read(item)
                if item.filename == "modelDescription.xml":
                    b = normalize_description(b)
                w.writestr(item.filename, b)
        os.replace(pending, dest)
