"""Resolve declared Modelica table resources under explicitly supplied library roots."""

from pathlib import Path
import json, re
import numpy as np
from .frontend import Unsupported


def read_matrix(path, key, sep, skip):
    if path.stat().st_size > 16000000:
        raise Unsupported("table file size budget")
    if path.suffix.lower() == ".csv":
        if len(sep) != 1:
            raise Unsupported("unsupported delimiter")
        x = np.loadtxt(path, delimiter=sep, skiprows=int(skip), ndmin=2)
    elif path.suffix.lower() == ".mat":
        from scipy.io import loadmat

        try:
            names = key.split(".")
            if not all(re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) for name in names):
                raise Unsupported("unsupported MAT variable name")
            x = loadmat(path, variable_names=names[:1]).get(names[0])
            if x is None:
                raise Unsupported("matrix name not found")
            for name in names[1:]:
                if x.size != 1 or not x.dtype.names or name not in x.dtype.names:
                    raise Unsupported("expected scalar MAT structure")
                x = x[name].item()
            if x.dtype.kind not in "fiu":
                raise Unsupported("nonnumeric MAT table")
        except NotImplementedError:
            import h5py

            with h5py.File(path, "r") as f:
                if "/" in key or not isinstance(
                    f.get(key, getlink=True), h5py.HardLink
                ):
                    raise Unsupported("invalid HDF5 dataset")
                arr = f[key]
                if arr.size > 200000 or arr.is_virtual or arr.external:
                    raise Unsupported("unavailable HDF5 dataset")
                x = np.array(arr).T
    elif path.suffix.lower() == ".txt":
        s = re.sub("#[^\n]*", "", path.read_text(encoding="utf-8-sig"))
        decl = re.search(
            r"\b(?:double|float)\s+"
            + re.escape(key)
            + r"\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)",
            s,
        )
        if decl is None:
            raise Unsupported("matrix name not found")
        rows, cols = map(int, decl.groups())
        tokens = re.split(
            r"[\s,;]+",
            re.split(r"\b(?:double|float)\b", s[decl.end() :], maxsplit=1)[0].strip(),
        )
        if rows * cols != len(tokens):
            raise Unsupported("matrix size mismatch")
        x = np.array(tokens, dtype=float).reshape(rows, cols)
    else:
        raise Unsupported("unsupported table file type")
    if x.ndim != 2 or x.size > 8192 or np.iscomplexobj(x) or not np.isfinite(x).all():
        raise Unsupported("invalid table file")
    return np.asarray(x, dtype=float)


RESOURCE = re.compile(
    r'(ExternalCombi(?:1D|2D|Time)?Table(?:[12]D)?\.constructor\()"([^"]+)",\s*"([^"]+)",\s*\{\},(.*?),\s*"([^"]+)",\s*(\d+)\)'
)


def expand_files(lines, msl):
    if msl is None:
        return lines
    base = Path(msl).resolve()

    def resolve(match):
        prefix, key, filename, body, sep, skip = match.groups()
        if filename == "NoName":
            return match[0]
        tail = (
            filename.split("modelica://")[-1] if "modelica://" in filename else filename
        )
        path = (base / tail).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise Unsupported("missing or external table resource")
        a = read_matrix(path, key, sep, skip)
        literal = (
            json.dumps(a.tolist(), allow_nan=False).replace("[", "{").replace("]", "}")
        )
        return (
            prefix
            + '"NoName", "NoName", '
            + literal
            + ","
            + body
            + ', "'
            + sep
            + '", '
            + skip
            + ")"
        )

    return [
        RESOURCE.sub(resolve, line) if ".constructor(" in line else line
        for line in lines
    ]


def table_path(root, uri):
    """Accept loadResource's resolved filename as well as an MSL URI."""
    if not root or not isinstance(uri, str):
        raise Unsupported("unresolved table URI")
    base = Path(root).resolve()
    if uri.startswith("modelica://"):
        path = base / uri[len("modelica://") :]
    elif Path(uri).is_absolute():
        path = Path(uri)
    else:
        raise Unsupported("unresolved table URI")
    path = path.resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise Unsupported("missing or external table resource")
    return path


def snapshot_tables(storage, root):
    """Keep the cached DAE self-contained, including literal table resources.

    Only package MSL table data. No paths from a deserialized cache are read
    unless the caller explicitly supplies a library root.
    """
    import base64

    nodes = storage["expressions"]["nodes"]
    files = {}
    for v in storage["variables"]:
        if not v["name"].endswith(".fileName"):
            continue
        b = v["attributes"]["binding"]
        if b is None:
            continue
        uri = nodes[b].get("literal", {}).get("string")
        if not uri or uri in files:
            continue
        try:
            path = table_path(root, uri)
        except Unsupported:
            continue
        if (
            path.suffix.lower() not in (".txt", ".csv", ".mat")
            or path.stat().st_size > 16_000_000
        ):
            continue
        if not any(
            path.is_relative_to(Path(root).resolve() / package / "Resources/Data")
            for package in ("Modelica", "ModelicaTest")
        ):
            continue
        files[uri] = base64.b64encode(path.read_bytes()).decode("ascii")
    if files:
        storage["ff_table_files"] = files
    return storage


def table_matrix(storage, uri, key, delimiter, skip):
    """Use the exact bytes bound by a cached input's digest."""
    if uri not in storage.get("ff_table_files", {}):
        return read_matrix(table_path(storage.get("ff_msl"), uri), key, delimiter, skip)
    import base64, tempfile

    ext = Path(uri).suffix.lower()
    raw = storage["ff_table_files"][uri]
    if ext not in (".txt", ".csv", ".mat") or len(raw) > 22_000_000:
        raise Unsupported("invalid table snapshot")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("table" + ext)
        path.write_bytes(base64.b64decode(raw, validate=True))
        return read_matrix(path, key, delimiter, skip)
