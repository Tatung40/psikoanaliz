"""Exact intermediate source view for the frozen D4 production manifest."""
OLD="    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter'}):".encode()
NEW="    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter', 'core.frequency_qualified_intervals', 'core.equating_shared_uncertainty', 'core.equating_ctt', 'ui.equating_view'}):".encode()
NOTICE_NEW="        # Licence, attribution and citation notices conveyed with the project sources (no licence is inferred).\n        for notice in ['LICENSE', 'COPYRIGHT_NOTICE.md', 'THIRD_PARTY_LICENSES.md', 'REFERENCES.md', 'CITATION.cff',\n                       *sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'licenses' / 'upstream').glob('*'))]:\n            if (ROOT / notice).is_file() and notice not in present:\n                archive.write(ROOT / notice, notice)\n                present.add(notice)\n        archive.writestr('README.txt', 'Licence, copyright and citation notices: see COPYRIGHT_NOTICE.md and THIRD_PARTY_LICENSES.md.\\n'\n                         'Exact prepared inputs are embedded in analysis.py and analysis-input.json.\\n'\n".encode()
NOTICE_OLD="        archive.writestr('README.txt', 'Exact prepared inputs are embedded in analysis.py and analysis-input.json.\\n'\n".encode()
# R script conveyed for core.gtheory as well (validation/SOURCE_AMENDMENTS.json): exact reversal.
GTHEORY_NEW="    needed = any(c.get('module') in ('core.generalizability_advanced','core.gtheory') and c.get('function')=='analyze' for c in calls)".encode()
GTHEORY_OLD="    needed = any(c.get('module')=='core.generalizability_advanced' and c.get('function')=='analyze' for c in calls)".encode()
def restore(data):
    if data.count(GTHEORY_NEW)==1:
        data=data.replace(GTHEORY_NEW,GTHEORY_OLD)
    # F7 transport only. Verify both complete files before applying the earlier amendments.
    import hashlib
    if hashlib.sha256(data).hexdigest() == "addef424146fb09e1ea0ad39e712104e9b1ec6c0747716f3ee4b860ba262ff9a":
        current = b"""\
    RUNTIME = Path(tempfile.mkdtemp(prefix="psikoanaliz-runtime-"))
    # Stream to disk. Materialize only manifest members verified below.
    with tempfile.TemporaryFile() as source:
        with urllib.request.urlopen(url, timeout=90) as response:
            while chunk := response.read(1024 * 1024):
                if source.tell() + len(chunk) > 256 * 1024**2:
                    raise SystemExit("Source archive exceeds 256 MiB. Use the offline ZIP.")
                source.write(chunk)
        with zipfile.ZipFile(source) as archive:
            prefix = "psikoanaliz-" + commit + "/"
            remaining = 256 * 1024**2
            for name in MANIFEST["runtime_sha256"]:
                relative = Path(name)
                if relative.anchor or ".." in relative.parts:
                    raise SystemExit("Invalid runtime path")
                item = archive.getinfo(prefix + relative.as_posix())
                remaining -= item.file_size
                if remaining < 0:
                    raise SystemExit("Expanded source limit exceeded")
                target = RUNTIME / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(item))
"""
        prior = b"""\
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = response.read(50_000_001)
    if len(payload) > 50_000_000:
        raise SystemExit("Unexpected source archive size; use the offline ZIP.")
    RUNTIME = Path(tempfile.mkdtemp(prefix="psikoanaliz-runtime-"))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for item in archive.infolist():
            parts = Path(item.filename).parts[1:]
            if not parts or ".." in parts:
                continue
            if not ((parts[0] in ("core", "reports") and item.filename.endswith(".py")) or "/".join(parts) in MANIFEST["runtime_sha256"]):
                continue
            target = RUNTIME.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(item))
"""
        # F7 in-process scripts now restore the caller's import path on exit.
        begin = data.index(b"results = []\n\ndef _replay_call(call):")
        end = data.index(b'print("Execution complete;', begin)
        body = data[begin:data.index(b"\n_saved_path = sys.path[:]")].split(b"def _replay_call(call):\n", 1)[1]
        original_loop = b'sys.path.insert(0, str(RUNTIME))\nresults = []\nfor call in MANIFEST["calls"]:\n'
        data = data[:begin] + original_loop + body + data[end:]
        data = data.replace(current, prior, 1)
        for variable in (b'p', b'path'):
            data = data.replace(variable + b'.relative_to(ROOT).as_posix()', b'str(' + variable + b'.relative_to(ROOT))')
        if hashlib.sha256(data).hexdigest() != "b3dbc5df075586e019008b1038f34f463fad9f8ddb29a6d2e6bb03fd8e2ca2f1":
            raise ValueError("F7 transport reversal mismatch")
    # Documented licence-notice amendment (validation/SOURCE_AMENDMENTS.json, PR #299): exact reversal.
    if data.count(NOTICE_NEW)==1:
        data=data.replace(NOTICE_NEW,NOTICE_OLD)
    if data.count(NEW)!=1:
        raise ValueError("Replay amendment anchor missing or ambiguous")
    return data.replace(NEW,OLD)
