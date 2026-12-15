"""Assemble the exact corresponding source for one built container image and verify completeness.

Input: container_inventory.json produced by tools/container_inventory.sh from that same image.
Output (directory given as argv[2]): debian/, cran/, pypi/, SOURCES.sha256, COMPLETENESS.json.
- Debian: every (source package, source version) in the image; .dsc from deb.debian.org / security.debian.org,
  falling back to snapshot.debian.org; every file listed in the .dsc is fetched and checked against its sha256.
- R: every CRAN package installed in site-library (src/contrib, else Archive); R base and recommended packages must
  map to Debian r-base / r-cran-* source packages already collected.
- Python: the PyPI sdist of every installed distribution, verified against the PyPI sha256.
- Bundled wheel runtimes with no verifiable exact source (BLOCKED_COMPONENTS) are reported, never guessed.
Exit status 1 if any required source is missing or fails verification.
"""
import hashlib, json, re, sys, time, urllib.error, urllib.request
from pathlib import Path

INV, OUT = Path(sys.argv[1]), Path(sys.argv[2])
COPYLEFT = re.compile(r"GPL|LGPL|MPL|EPL|CDDL", re.I)
BLOCKED_COMPONENTS = {
    "numpy.libs/libgfortran, numpy.libs/libquadmath, scipy.libs/libgfortran, scipy.libs/libquadmath":
        "Wheel-bundled GCC runtime (GPL-3.0-or-later WITH GCC-exception-3.1; LGPL-2.1-or-later). Binaries are stripped "
        "(.comment empty); co-bundled OpenBLAS was built with GCC 10.2.1 20210130 (manylinux2014 devtoolset-10), but the "
        "exact GCC source release of the grafted runtime cannot be verified from the artifacts."}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eser-source-assembler"}), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
        time.sleep(3 * (i + 1))
    return None


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def debian(src, ver, problems, sums):
    v = ver.split(":", 1)[-1]; pre = src[:4] if src.startswith("lib") else src[0]; dsc_name = f"{src}_{v}.dsc"
    bases = [f"https://deb.debian.org/debian/pool/main/{pre}/{src}/", f"https://security.debian.org/debian-security/pool/updates/main/{pre}/{src}/"]
    base = dsc = None
    for b in bases:
        dsc = get(b + dsc_name)
        if dsc: base = b; break
    if dsc is None:  # snapshot.debian.org fallback with per-file hashes
        info = get(f"https://snapshot.debian.org/mr/package/{src}/{ver}/srcfiles?fileinfo=1")
        if not info:
            problems.append(f"debian {src} {ver}: source not found"); return
        j = json.loads(info)
        for h, meta in j.get("fileinfo", {}).items():
            name = meta[0]["name"]; data = get(f"https://snapshot.debian.org/file/{h}")
            if data is None or hashlib.sha1(data).hexdigest() != h:
                problems.append(f"debian {src} {ver}: {name} missing or sha1 mismatch"); continue
            sums[f"debian/{src}/{name}"] = save(OUT / "debian" / src / name, data)
        return
    sums[f"debian/{src}/{dsc_name}"] = save(OUT / "debian" / src / dsc_name, dsc)
    text = dsc.decode("utf-8", "replace")
    block = re.search(r"^Checksums-Sha256:\n((?: .+\n?)+)", text, re.M)
    if not block:
        problems.append(f"debian {src} {ver}: .dsc lacks Checksums-Sha256"); return
    for line in block.group(1).strip().splitlines():
        sha, _size, name = line.split()
        data = get(base + name)
        if data is None or hashlib.sha256(data).hexdigest() != sha:
            problems.append(f"debian {src} {ver}: {name} missing or sha256 mismatch"); continue
        sums[f"debian/{src}/{name}"] = save(OUT / "debian" / src / name, data)


def main():
    inv = json.loads(INV.read_text()); problems, sums, report = [], {}, {}
    sources = sorted({(p["source"], p["source_version"]) for p in inv["os_packages"]})
    for src, ver in sources:
        debian(src, ver, problems, sums)
    report["debian_source_packages"] = len(sources)
    debs = {p["package"] for p in inv["os_packages"]}; srcs = {s for s, _ in sources}
    cran = [r for r in inv["r_packages"] if r.get("Repository") == "CRAN"]
    for r in cran:
        name = f"{r['Package']}_{r['Version']}.tar.gz"
        data = get(f"https://cloud.r-project.org/src/contrib/{name}") or get(f"https://cloud.r-project.org/src/contrib/Archive/{r['Package']}/{name}")
        if data is None: problems.append(f"cran {name}: not found"); continue
        sums[f"cran/{name}"] = save(OUT / "cran" / name, data)
    for r in inv["r_packages"]:
        if r.get("Repository") == "CRAN": continue
        if str(r["License"]).startswith("Part of R"):
            if "r-base" not in srcs: problems.append(f"R base {r['Package']}: Debian r-base source missing")
        elif f"r-cran-{r['Package'].lower()}" not in debs:
            problems.append(f"R {r['Package']} {r['Version']} ({r['License']}): no CRAN record and no Debian r-cran package")
    report["cran_packages"] = len(cran)
    pypi_missing = []
    for d in inv["python"]:
        meta = get(f"https://pypi.org/pypi/{d['name']}/{d['version']}/json")
        sd = [u for u in json.loads(meta)["urls"] if u["packagetype"] == "sdist"] if meta else []
        lic = f"{d.get('license_expression') or ''} {d.get('license') or ''}"
        if not sd:
            (problems if COPYLEFT.search(lic) else pypi_missing).append(f"pypi {d['name']} {d['version']}: no sdist"); continue
        data = get(sd[0]["url"])
        if data is None or hashlib.sha256(data).hexdigest() != sd[0]["digests"]["sha256"]:
            problems.append(f"pypi {sd[0]['filename']}: download or sha256 mismatch"); continue
        sums[f"pypi/{sd[0]['filename']}"] = save(OUT / "pypi" / sd[0]["filename"], data)
    report.update(python_distributions=len(inv["python"]), python_without_sdist_permissive=pypi_missing,
                  files=len(sums), problems=problems, blocked_components=BLOCKED_COMPONENTS,
                  complete_except_blocked=not problems)
    (OUT / "SOURCES.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(sums.items())))
    (OUT / "COMPLETENESS.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "blocked_components"}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
