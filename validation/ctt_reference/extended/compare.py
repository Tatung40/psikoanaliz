"""Application versus R, and R versus the archived MASTER_CTT_R_REFERENCE.json. Exit 1 on any disagreement. Usage: python compare.py OUT_DIR"""
import json, sys
from pathlib import Path

d = Path(sys.argv[1]); P, R = (json.loads((d / f"{n}.json").read_text()) for n in ("python", "r"))
archive = {(r["fixture"], r["statistic"]): r for r in json.loads(
    (Path(__file__).resolve().parents[2] / "global_output_closure/MASTER_CTT_R_REFERENCE.json").read_text())["rows"]}
rows = []
for nm, p in P.items():
    r = R[nm]
    value = {"alpha": (p["alpha"], r["alpha"]), "omega_std_ml": (p["omega_std_ml"], r["omega_std_ml"]),
             "omega_raw_ml (lavaan raw CFA)": (p["omega_raw_ml"], r["omega_raw_ml"]),
             "spearman_brown_odd_even (R formula)": (p["sb_odd_even"], r["sb_odd_even"]),
             "guttman_lambda4_odd_even (R formula)": (p["guttman_l4_odd_even"], r["guttman_l4_odd_even"]),
             "feldt_brennan_cov (R formula)": (p["cov"]["feldt_brennan"], r["feldt_brennan"]),
             "feldt_brennan vs reliacoef::feldt": (p["cov"]["feldt_brennan"], r["reliacoef_feldt"]),
             "feldt_gilmer vs reliacoef::gilmer": (p["cov"]["feldt_gilmer"], r["reliacoef_gilmer"]),
             **{f"{k}(cor)": (p["cor"][k], r[k]) for k in ("lambda1", "lambda2", "lambda3", "lambda6")}}
    if nm == "binary": value["kr21 (R formula)"] = (p["kr21"], r["kr21"])
    assert r["proper"], f"{nm}: factor solution not converged or improper"
    for name, (a, b) in value.items():
        old = archive.pop((nm, name)); error = abs(a - b)
        rows.append(dict(fixture=nm, statistic=name, python=a, r=b, abs_error=error, tolerance=old["tolerance"],
                         r_change_from_archive=abs(b - old["r"]), agree=error <= old["tolerance"] and abs(b - old["r"]) <= 1e-8))
missing = [k for k in archive if not k[1].startswith("lavaan_converged")]
ok = all(r["agree"] for r in rows) and not missing
json.dump(dict(agree_all=ok, versions=R["versions"], rows=rows), open(d / "COMPARISON_EXTENDED.json", "w"), indent=1)
print(f"{len(rows)} statistics, agree_all={ok}, missing={missing}, largest R change from archive "
      f"{max(r['r_change_from_archive'] for r in rows):.1e}, R packages {R['versions']}")
sys.exit(not ok)
