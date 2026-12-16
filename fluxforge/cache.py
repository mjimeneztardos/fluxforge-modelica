"""Optional local C build cache. Use a private trusted directory for native binaries."""

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


def compile_unit(command, src, output, cache_dir):
    entry = None
    if cache_dir:
        compiler = Path(shutil.which(command[0]) or command[0]).resolve(strict=True)
        version = subprocess.run(
            [str(compiler), "--version"], capture_output=True, check=True, timeout=15
        ).stdout
        sysinfo = [
            platform.system(),
            platform.machine(),
            platform.libc_ver(),
            str(compiler),
            command[1:-2],
            command[-1],
            {
                k: os.getenv(k)
                for k in (
                    "PATH",
                    "LIBRARY_PATH",
                    "COMPILER_PATH",
                    "CPATH",
                    "C_INCLUDE_PATH",
                    "GCC_EXEC_PREFIX",
                    "SDKROOT",
                    "MACOSX_DEPLOYMENT_TARGET",
                    "SOURCE_DATE_EPOCH",
                )
            },
        ]
        h = hashlib.sha256(
            json.dumps(sysinfo, sort_keys=True).encode()
            + version
            + compiler.read_bytes()
        )
        for source in sorted(src.iterdir()):
            if source.is_file():
                h.update(
                    source.name.encode()
                    + b"\0"
                    + hashlib.sha256(source.read_bytes()).digest()
                )
        directory = Path(cache_dir).resolve()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        entry = directory / (h.hexdigest() + ".bin")
        if entry.is_file():
            blob = entry.read_bytes()
            if len(blob) > 32 and hashlib.sha256(blob[32:]).digest() == blob[:32]:
                output.write_bytes(blob[32:])
                return "hit"
    proc = subprocess.run(
        command, cwd=src, capture_output=True, text=True, timeout=180, check=False
    )
    if proc.returncode:
        raise RuntimeError("C compiler failed\n" + proc.stderr[:2200])
    if entry is not None:
        data = output.read_bytes()
        with tempfile.TemporaryDirectory(dir=entry.parent) as d:
            tmp = Path(d) / "binary"
            tmp.write_bytes(hashlib.sha256(data).digest() + data)
            os.replace(tmp, entry)
        return "miss"
    return "disabled"


def dae_key(source, model, msl, libraries, params):
    """Hash the explicit source closure. No timestamp-only shortcuts."""
    import importlib.metadata, sys

    source = Path(source).resolve(strict=True)
    roots = [source] + [Path(p).resolve(strict=True) for p in libraries]
    if msl:
        roots.extend(
            (Path(msl) / p).resolve(strict=True)
            for p in ("Modelica", "ModelicaServices", "Complex.mo")
        )
    info = [
        "rumoca-dae-59-v1",
        importlib.metadata.version("rumoca"),
        sys.platform,
        platform.machine(),
        str(Path.cwd()),
        os.environ.get("MODELICAPATH"),
        list(map(str, roots)),
        model,
        params,
    ]
    h = hashlib.sha256(json.dumps(info, sort_keys=True, allow_nan=False).encode())
    files = set()
    for p in roots:
        if p.is_file():
            files.add(p)
            if (p.parent / "package.mo").exists():
                p = p.parent
                while (p.parent / "package.mo").exists() and p != p.parent:
                    p = p.parent
            else:
                continue

        def fail(exc):
            raise exc

        for folder, dirs, entries in os.walk(p, onerror=fail):
            base = Path(folder)
            if any((base / d).is_symlink() for d in dirs):
                raise ValueError(
                    "source cache requires a tree without linked directories"
                )
            for f in entries:
                if f.lower().endswith((".mo", ".moc", ".order")):
                    files.add(base / f)
    for f in sorted(files):
        h.update(os.fsencode(str(f)) + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def load_cached(source, model, msl, libraries, params, cache_dir):
    """Store JSON, never pickles. Restrict use to closed, trusted Modelica trees."""
    from .frontend import load

    inputs = (source, model, msl, libraries, params)
    folder = Path(cache_dir).resolve() / "dae"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = dae_key(*inputs)
    path = folder / (key + ".json")
    if path.is_file():
        raw = path.read_bytes()
        if len(raw) > 65 and hashlib.sha256(raw[65:]).hexdigest().encode() == raw[:64]:
            return json.loads(raw[65:]), "hit"
    result = load(*inputs)
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    if key != dae_key(*inputs):
        raise RuntimeError("source changed during translation")
    with tempfile.TemporaryDirectory(dir=folder) as d:
        tmp = Path(d) / "pending"
        tmp.write_bytes(hashlib.sha256(raw).hexdigest().encode() + b"\n" + raw)
        os.replace(tmp, path)
    return result, "miss"
