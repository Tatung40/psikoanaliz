"""Identify the exact RPM origin of GCC runtimes grafted into the installed numpy/scipy wheels by binary match.

For every numpy.libs/scipy.libs lib{gfortran,quadmath}*.so the .text and .rodata sections (untouched by
auditwheel/patchelf) are hashed and compared with the same library extracted from candidate RPMs of the manylinux
base distributions (CentOS 7 incl. SCL devtoolsets for manylinux2014; AlmaLinux 8 for manylinux_2_28). A library is
identified only on an exact match of both sections; its source RPM is then downloaded and hashed. No match -> exit 1.
Usage: python tools/trace_gcc_runtime.py <site-packages> <outdir>
"""
import hashlib, json, re, subprocess, sys, tempfile, urllib.request
from pathlib import Path

SITE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
C7 = "https://vault.centos.org/7.9.2009"
REPOS = [f"{C7}/os/x86_64/Packages/", f"{C7}/updates/x86_64/Packages/", f"{C7}/sclo/x86_64/rh/Packages/d/"] + \
    [f"https://repo.almalinux.org/vault/8.{n}/{r}/x86_64/os/Packages/" for n in range(3, 11) for r in ("BaseOS", "AppStream")] + \
    [f"https://repo.almalinux.org/almalinux/8/{r}/x86_64/os/Packages/" for r in ("BaseOS", "AppStream")]
NAME = re.compile(r'href="((?:devtoolset-\d+-|gcc-toolset-\d+-)?lib(?:gfortran|quadmath)\d*-\d[^"]*\.x86_64\.rpm)"')


def get(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eser-provenance"}), timeout=180) as r:
            return r.read()
    except Exception:
        return None


def sections(path):
    out = {}
    for sec in (".text", ".rodata"):
        with tempfile.NamedTemporaryFile() as t:
            if subprocess.run(["objcopy", "-O", "binary", f"--only-section={sec}", str(path), t.name], capture_output=True).returncode:
                return None
            out[sec] = hashlib.sha256(Path(t.name).read_bytes()).hexdigest()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets = {str(p.relative_to(SITE)): sections(p) for d in ("numpy.libs", "scipy.libs") for p in sorted((SITE / d).glob("lib*.so*"))
               if re.match(r"lib(gfortran|quadmath)", p.name)}
    found, tried = {}, []
    for repo in REPOS:
        index = get(repo)
        if not index: continue
        for rpm in sorted(set(NAME.findall(index.decode("utf-8", "replace")))):
            if all(t in found for t in targets): break
            data = get(repo + rpm)
            if not data: continue
            tried.append(repo + rpm)
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "p.rpm").write_bytes(data)
                subprocess.run(f"rpm2cpio p.rpm | cpio -idm --quiet", shell=True, cwd=d, check=False)
                for lib in Path(d).rglob("lib*.so*"):
                    if lib.is_symlink() or not lib.is_file(): continue
                    sig = sections(lib)
                    for t, ts in targets.items():
                        if t not in found and sig and sig == ts:
                            srpm = subprocess.run(["rpm", "-qp", "--qf", "%{SOURCERPM}", str(Path(d) / "p.rpm")], capture_output=True, text=True).stdout
                            found[t] = dict(rpm=repo + rpm, rpm_sha256=hashlib.sha256(data).hexdigest(), file=str(lib.relative_to(d)),
                                            sections_sha256=ts, source_rpm=srpm)
    srpms = {}
    for t, f in found.items():
        name = f["source_rpm"]
        if name in srpms: f["source_rpm_sha256"] = srpms[name]["sha256"]; continue
        base = f["rpm"].split("/x86_64/")[0]
        cands = [base + "/Source/SPackages/" + name] if "vault.centos.org" in base else \
                [base.replace("/os", "") + "/Source/Packages/" + name, base + "/Source/Packages/" + name,
                 re.sub(r"/(BaseOS|AppStream)/.*", r"/\1/Source/Packages/", f["rpm"]) + name]
        cands += [re.sub(r"/(os|updates)/x86_64/Packages/.*|/sclo/x86_64/rh/Packages/.*", "", f["rpm"]) + p + name
                  for p in ("/os/Source/SPackages/", "/updates/Source/SPackages/", "/sclo/Source/rh/")]
        cands += [f"https://vault.almalinux.org/8.{n}/{r}/Source/Packages/{name}" for n in range(3, 11) for r in ("BaseOS", "AppStream")]
        for u in cands:
            data = get(u)
            if data:
                (OUT / name).write_bytes(data); srpms[name] = dict(url=u, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)); break
        f["source_rpm_sha256"] = srpms.get(name, {}).get("sha256")
    report = dict(targets=targets, identified=found, source_rpms=srpms, candidates_tried=len(tried),
                  unidentified=[t for t in targets if t not in found], missing_sources=[t for t, f in found.items() if not f.get("source_rpm_sha256")])
    (OUT / "GCC_RUNTIME_PROVENANCE.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "targets"}, indent=1))
    sys.exit(1 if report["unidentified"] or report["missing_sources"] else 0)


if __name__ == "__main__":
    main()
