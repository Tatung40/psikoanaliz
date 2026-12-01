"""Actual sklearn-backed APIs versus one independent deterministic base-R run.

Includes one normal-model EM/independent R ML comparison and two OLS single-imputation targets.
No MI, Monte Carlo, psychometric calibration or uncertainty/Type-I certificate.
Missing R is PENDING/NOT EXECUTED and exits nonzero; no substitute reference.
"""
import argparse
import csv
import hashlib
import io
import os
import tempfile
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from core.missing_imputation import apply

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures.json"
PROTOCOL = HERE / "PROTOCOL.md"


def _json_default(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__+" is not JSON serializable")


def _sources():
    return [FIXTURES,HERE/"reference.R",Path(__file__).resolve(),ROOT/"core/missing_imputation.py",
            ROOT/"core/missing_advisor.py",ROOT/"core/missing_gaussian.py",ROOT/"core/missing_regression.py",
            PROTOCOL,*sorted(HERE.glob("*AMENDMENT*.md"))]


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fixture_frame(case):
    frame = pd.DataFrame(case["data"], columns=case["columns"],
                         index=[101 + 3 * i for i in range(len(case["data"]))])
    for column, kind in zip(case["columns"], case["kinds"]):
        if kind == "numeric":
            frame[column] = frame[column].astype(float)
    return frame


def _expected(case, original):
    expected = original.copy(deep=True)
    for row, column, value in case["expected_updates"]:
        assert pd.isna(original.iloc[row][column]), "Fixture attempts to replace an observed value"
        expected.loc[original.index[row], column] = value
    return expected.iloc[case["expected_kept_rows"]].copy()


def exact_frame(actual, expected, kinds):
    """NA masks and all values exact; no numerical tolerance or dtype coercion."""
    assert list(actual.columns) == list(expected.columns), "Columns/order changed"
    assert len(actual) == len(expected), "Row count changed"
    for column, kind in zip(expected.columns, kinds):
        a, b = actual[column], expected[column]
        missing_a, missing_b = a.isna().to_numpy(), b.isna().to_numpy()
        assert np.array_equal(missing_a, missing_b), column + ": missingness changed"
        if kind == "numeric":
            assert np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True), column + ": value mismatch"
        else:
            assert a.to_numpy(object)[~missing_a].tolist() == b.to_numpy(object)[~missing_b].tolist(), column + ": category/ID mismatch"


def python_case(case):
    original = _fixture_frame(case)
    try:
        result = apply(original, case["selected"], case["method"],
                       neighbors=case["neighbors"], binary_round=case["binary_round"])
    except ValueError as exc:
        if case.get("expected_error"):
            return dict(status="EXPECTED REFUSAL", error=str(exc)), None
        return dict(status="FAIL", error=type(exc).__name__ + ": " + str(exc)), None
    except Exception as exc:
        return dict(status="FAIL", error=type(exc).__name__ + ": " + str(exc)), None
    if case.get("expected_error"):
        return dict(status="FAIL", error="Expected scientifically guarded refusal did not occur"), result
    try:
        expected = _expected(case, original)
        assert result.index.tolist() == expected.index.tolist(), "Original row-index/ID mapping changed"
        exact_frame(result, expected, case["kinds"])
        assert original.equals(_fixture_frame(case)), "Original dataframe mutated"
        before = original.loc[result.index]
        for column in original:
            observed = before[column].notna()
            assert before.loc[observed, column].tolist() == result.loc[observed, column].tolist(), column + ": observed value replaced"
        return dict(status="EXECUTED", n_before=len(original), n_after=len(result),
                    original_index=original.index.tolist(), output_index=result.index.tolist(),
                    expected_values_exact=True, observed_values_preserved=True), result
    except Exception as exc:
        return dict(status="FAIL", error=type(exc).__name__ + ": " + str(exc)), result


def _csv_frame(path, case, token):
    kinds = dict(zip(case["columns"], case["kinds"]))
    dtype = {column: float if kind == "numeric" else str for column, kind in kinds.items()}
    return pd.read_csv(path, dtype=dtype, keep_default_na=False, na_values=[token], float_precision="round_trip")



def _close(a,b,tol,rtol=0):
    a,b=np.asarray(a,float),np.asarray(b,float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"Nonfinite/mismatched reference"
    assert np.allclose(a,b,atol=tol,rtol=rtol),"Independent numerical mismatch"


def _prepare_extra(output,specification,write_inputs=True):
    extra={}
    for name in ("gaussian","regression"):
        case=specification[name];frame=_fixture_frame(case)
        if write_inputs:
            frame.to_csv(output/"inputs"/(name+".csv"),index=False,na_rep=specification["na_token"],float_format="%.17g")
        record=dict(Python=dict(status="FAIL"),R=dict(status="NOT EXECUTED"),status="PENDING")
        try:
            if name=="gaussian":
                from core.missing_gaussian import fit_em,little_mcar
                options=dict(variable_types=case["variable_types"],assume_normal=True,max_iter=1000,tol=1e-10)
                fit=fit_em(frame,case["selected"],**options)
                record["Python"]=dict(status=str(fit.get("status")),converged=bool(fit.get("converged")),
                    mean=np.asarray(fit.get("mean")).tolist(),covariance=np.asarray(fit.get("covariance")).tolist(),
                    loglik=fit.get("loglik"),iterations=fit.get("iterations"),n_used=fit.get("n_used"),
                    n_total=fit.get("n_total"),warnings=fit.get("warnings",[]))
                assert fit["converged"],"Python normal EM did not converge"
                little=little_mcar(frame,case["selected"],fit_result=fit,**options)
                record["Python"]["Little"]={k:little.get(k) for k in ("statistic","df","p","p_status")}
                assert little.get("p") is not None,"Little inference withheld under acknowledged reference model"
                fit["data"].to_csv(output/"Python/gaussian_data.csv",index=False,na_rep=specification["na_token"],float_format="%.17g")
                pd.DataFrame({"Variable":case["selected"],"Mean":fit["mean"]}).to_csv(output/"Python/gaussian_mean.csv",index=False)
                pd.DataFrame(fit["covariance"],index=case["selected"],columns=case["selected"]).to_csv(output/"Python/gaussian_covariance.csv")
                record["Python"]["status"]="EXECUTED"
            else:
                from core.missing_regression import regression_impute
                fitted=regression_impute(frame,case["targets"],case["predictors"],variable_types=case["variable_types"])
                result=fitted["data"]
                assert result.index.tolist()==frame.index.tolist()
                for column in frame:
                    observed=frame[column].notna()
                    assert frame.loc[observed,column].tolist()==result.loc[observed,column].tolist(),"Observed regression value replaced"
                result.to_csv(output/"Python/regression_data.csv",index=False,na_rep=specification["na_token"],float_format="%.17g")
                fitted["coefficients"].to_csv(output/"Python/regression_coefficients.csv",index=False,float_format="%.17g")
                record["Python"]=dict(status="EXECUTED",method_status=fitted["status"],
                    inferential_status=fitted["inferential_status"],warnings=fitted.get("warnings",[]),
                    coefficients=fitted["coefficients"].to_dict("records"))
        except Exception as exc:
            record["Python"]["status"]="FAIL";record["Python"]["error"]=type(exc).__name__+": "+str(exc)
        extra[name]=record
    return extra


def _compare_extra(output,specification,extra):
    statuses=pd.read_csv(output/"R/extra_status.csv",keep_default_na=False).set_index("Case")
    assert set(statuses.index)=={"gaussian","regression"},"Missing independent extra-reference family"
    for name,record in extra.items():
        try:
            row=statuses.loc[name];record["R"]=row.to_dict()
            assert row.Status=="EXECUTED" and record["Python"]["status"]=="EXECUTED","One independent engine failed"
            assert row.input_md5==hashlib.md5((output/"inputs"/(name+".csv")).read_bytes()).hexdigest(),"R input hash mismatch"
            case=specification[name]
            if name=="gaussian":
                metric=pd.read_csv(output/"R/gaussian_metrics.csv").iloc[0]
                assert str(metric.Converged).upper()=="TRUE","R normal MLE did not converge"
                mean=pd.read_csv(output/"R/gaussian_mean.csv")
                covariance=pd.read_csv(output/"R/gaussian_covariance.csv",index_col=0)
                assert mean.Variable.tolist()==case["selected"] and covariance.columns.tolist()==case["selected"]
                _close(record["Python"]["mean"],mean.Mean.to_numpy(),1e-5)
                _close(record["Python"]["covariance"],covariance.to_numpy(),1e-5)
                _close([record["Python"]["loglik"]],[metric.LogLik],1e-6)
                _close([record["Python"]["Little"]["statistic"]],[metric.Little_statistic],1e-5)
                assert int(record["Python"]["Little"]["df"])==int(metric.Little_df)
                _close([record["Python"]["Little"]["p"]],[metric.Little_p],1e-7)
                assert int(record["Python"]["n_used"])==int(metric.N_used)==95
                assert metric.FD_error_h1<=1e-5 and metric.FD_error_h2<=1e-5
                py_data=_csv_frame(output/"Python/gaussian_data.csv",case,specification["na_token"])
                r_data=_csv_frame(output/"R/gaussian_data.csv",case,specification["na_token"])
                original=_fixture_frame(case).reset_index(drop=True)
                for column,kind in zip(case["columns"],case["kinds"]):
                    assert np.array_equal(py_data[column].isna(),r_data[column].isna()),"Filled-data NA mask mismatch"
                    observed=original[column].notna()
                    if kind=="numeric":
                        assert np.array_equal(py_data.loc[observed,column],original.loc[observed,column])
                        assert np.array_equal(r_data.loc[observed,column],original.loc[observed,column])
                        valid=py_data[column].notna()
                        _close(py_data.loc[valid,column],r_data.loc[valid,column],1e-5,1e-6)
                    else:assert py_data[column].tolist()==r_data[column].tolist()==original[column].tolist()
                record["R"]["metrics"]=metric.to_dict()
                record["differences"]=dict(mean=float(np.max(np.abs(np.asarray(record["Python"]["mean"])-mean.Mean.to_numpy()))),
                    covariance=float(np.max(np.abs(np.asarray(record["Python"]["covariance"])-covariance.to_numpy()))),
                    loglik=abs(record["Python"]["loglik"]-metric.LogLik),
                    Little_statistic=abs(record["Python"]["Little"]["statistic"]-metric.Little_statistic),
                    Little_p=abs(record["Python"]["Little"]["p"]-metric.Little_p))
            else:
                py=_csv_frame(output/"Python/regression_data.csv",case,specification["na_token"])
                rr=_csv_frame(output/"R/regression_data.csv",case,specification["na_token"])
                assert py.ID.tolist()==rr.ID.tolist()
                for column,kind in zip(case["columns"],case["kinds"]):
                    if kind=="numeric":_close(py[column],rr[column],1e-10,1e-10)
                    else:assert py[column].tolist()==rr[column].tolist()
                pc=pd.read_csv(output/"Python/regression_coefficients.csv").set_index(["Target","Term"]).sort_index()
                rc=pd.read_csv(output/"R/regression_coefficients.csv").set_index(["Target","Term"]).sort_index()
                assert pc.index.tolist()==rc.index.tolist()
                _close(pc.Estimate,rc.Estimate,1e-10,1e-10)
                record["differences"]=dict(coefficients=float(np.max(np.abs(pc.Estimate-rc.Estimate))))
            record["status"]="PASS — LIMITED NUMERICAL REFERENCE"
        except Exception as exc:
            record["status"]="FAIL";record["error"]=type(exc).__name__+": "+str(exc)
    return extra


def run(output, protocol=PROTOCOL):
    output, protocol = Path(output), Path(protocol)
    protocol_bytes = protocol.read_bytes()  # prospective protocol required before execution
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; existing reference evidence is never overwritten")
    output.mkdir(parents=True, exist_ok=True)
    (output / "inputs").mkdir()
    (output / "Python").mkdir()
    (output / "R").mkdir()
    (output / "PROTOCOL.md").write_bytes(protocol_bytes)
    specification = json.loads(FIXTURES.read_text())
    cases = specification["cases"]
    token = specification["na_token"]
    results = {}
    manifest = []
    for case in cases:
        name = case["id"]
        assert name and name.replace("_", "").isalnum(), "Unsafe fixture name"
        original = _fixture_frame(case)
        input_path = output / "inputs" / (name + ".csv")
        original.to_csv(input_path, index=False, na_rep=token)
        record, frame = python_case(case)
        results[name] = dict(method=case["method"], Python=record,
                             R=dict(status="NOT EXECUTED"), status="PENDING")
        if frame is not None:
            frame.to_csv(output / "Python" / (name + ".csv"), index=False, na_rep=token)
        manifest.append(dict(case=name, method=case["method"], input="inputs/" + name + ".csv",
            output="R/" + name + ".csv", selected="|".join(case["selected"]),
            classes="|".join(case["kinds"]), neighbors=case["neighbors"],
            binary_round="TRUE" if case["binary_round"] else "FALSE"))
    with (output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader();writer.writerows(manifest)
    extra=_prepare_extra(output,specification)
    report = dict(status="PENDING",extra=extra, R_execution="NOT EXECUTED", scope=specification["scope"],
                  acceptance=specification["acceptance"], results=results,
                  versions=dict(Python=platform.python_version(), numpy=version("numpy"),
                                pandas=version("pandas"), sklearn=version("scikit-learn"),
                                scipy=version("scipy"),statsmodels=version("statsmodels"),R="NOT EXECUTED"),
                  sha256={str(path.relative_to(ROOT)): _hash(path) for path in _sources()},
                  protocol=dict(path=str(protocol), sha256=hashlib.sha256(protocol_bytes).hexdigest()),
                  cli_provenance=dict(argv=sys.argv,ci={key:os.environ.get(key) for key in ("GITHUB_RUN_ID","GITHUB_SHA","GITHUB_REPOSITORY")}),
                  warnings=["Single imputation does not propagate missing-data uncertainty.",
                            "Little p is normal-model asymptotic screening: nonrejection does not prove MCAR; rejection does not distinguish MAR/MNAR. No Type-I/coverage certificate.",
                            "Normal EM is specialized joint-normal observed likelihood plus conditional means, not generic analysis-level FIML or multiple imputation.",
                            "KNN scope: exactly k=1 with unique nearest donors or recorded no-overlap mean fallback."])
    rscript = shutil.which("Rscript")
    if rscript:
        command = [rscript, str(HERE / "reference.R"), str(output.resolve())]
        try:
            with (output / "R_stdout.log").open("w") as stdout, (output / "R_stderr.log").open("w") as stderr:
                completed = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=60)
            if completed.returncode != 0:
                raise RuntimeError("Base-R reference exited " + str(completed.returncode))
            report["R_execution"] = "EXECUTED"
            rows = list(csv.DictReader((output / "R_summary.csv").open()))
            assert len(rows) == len(cases), "Incomplete independent R case family"
            report["versions"]["R"]=rows[0]["R"]
            references = {row["case"]: row for row in rows}
            assert len(references) == len(cases) and set(references) == set(results), "Duplicate/missing R cases"
            for case in cases:
                name = case["id"];record = results[name];reference = references[name]
                record["R"] = reference
                try:
                    assert reference["input_md5"] == hashlib.md5((output / "inputs" / (name + ".csv")).read_bytes()).hexdigest(), "R input hash mismatch"
                    assert reference["reference_md5"] == hashlib.md5((HERE / "reference.R").read_bytes()).hexdigest(), "R source hash mismatch"
                    assert reference["protocol_md5"] == hashlib.md5(protocol_bytes).hexdigest(), "R protocol hash mismatch"
                    if case.get("expected_error"):
                        assert record["Python"]["status"] == "EXPECTED REFUSAL" and reference["status"] == "ERROR", "Refusal contract mismatch"
                        record["status"] = "PASS — EXPECTED REFUSAL"
                    else:
                        assert record["Python"]["status"] == "EXECUTED" and reference["status"] == "EXECUTED", "One engine failed: " + str(record)
                        actual_python = _csv_frame(output / "Python" / (name + ".csv"), case, token)
                        actual_r = _csv_frame(output / "R" / (name + ".csv"), case, token)
                        exact_frame(actual_python, actual_r, case["kinds"])
                        assert reference["output_md5"] == hashlib.md5((output / "R" / (name + ".csv")).read_bytes()).hexdigest(), "R output hash mismatch"
                        exact_frame(actual_r, _expected(case, _fixture_frame(case)).reset_index(drop=True), case["kinds"])
                        record["status"] = "PASS — EXACT DETERMINISTIC FIXTURE"
                except Exception as exc:
                    record["status"] = "FAIL"
                    record["error"] = type(exc).__name__ + ": " + str(exc)
            report["extra"]=_compare_extra(output,specification,extra)
            report["status"] = "PASS" if (all(value["status"].startswith("PASS") for value in results.values()) and
                all(value["status"].startswith("PASS") for value in report["extra"].values())) else "FAIL"
        except Exception as exc:
            report["status"] = "FAIL"
            report["error"] = type(exc).__name__ + ": " + str(exc)
    else:
        report["R_reason"] = "Rscript unavailable; independent comparison NOT EXECUTED"
        if any(row["Python"]["status"] == "FAIL" for row in [*results.values(),*extra.values()]):
            report["status"] = "FAIL"
    report["raw_inputs"]={str(path.relative_to(output)):path.read_text() for path in (output/"inputs").glob("*.csv")}
    report["raw_reference"]={str(path.relative_to(output)):path.read_bytes().decode("utf-8") for path in output.rglob("*")
       if path.is_file() and (path.parent.name=="R" or path.name in ("R_summary.csv","R_sessionInfo.txt","R_stdout.log","R_stderr.log"))}
    report["raw_python"]={str(path.relative_to(output)):path.read_bytes().decode("utf-8") for path in (output/"Python").glob("*.csv")}
    report["files_sha256"] = {str(path.relative_to(output)): _hash(path)
                              for path in output.rglob("*") if path.is_file()}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False,default=_json_default) + "\n")
    return report



def verify_archive(path):
    """Replay only Python against captured actual R bytes; never call R."""
    archived=json.loads(Path(path).read_text())
    assert archived["status"]=="PASS" and archived["R_execution"]=="EXECUTED","No successful independent R evidence"
    assert archived["protocol"]["sha256"]==_hash(PROTOCOL),"Prospective protocol changed"
    sources={str(source.relative_to(ROOT)):source for source in _sources()}
    assert set(archived["sha256"])==set(sources),"Reference source family changed"
    from validation.source_pins import matches
    for name,source in sources.items():
        assert matches(name,archived["sha256"][name],_hash(source)),"Frozen reference/source changed: "+name
    for container in ("raw_reference","raw_python","raw_inputs"):
        for name,text in archived[container].items():
            assert hashlib.sha256(text.encode("utf-8")).hexdigest()==archived["files_sha256"][name],"Archived bytes changed: "+name
    specification=json.loads(FIXTURES.read_text())
    assert set(archived["results"])=={case["id"] for case in specification["cases"]},"Fixture family changed"
    with tempfile.TemporaryDirectory(prefix="missing-reference-audit-") as directory:
        output=Path(directory)
        for sub in ("inputs","Python","R"):(output/sub).mkdir()
        for name,text in {**archived["raw_reference"],**archived["raw_inputs"]}.items():
            relative=Path(name)
            assert not relative.is_absolute() and ".." not in relative.parts
            target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(text.encode("utf-8"))
        for case in specification["cases"]:
            name=case["id"];old=archived["results"][name]
            assert old["status"].startswith("PASS"),"Historical failure cannot become a PASS"
            py_record,frame=python_case(case)
            original=_fixture_frame(case)
            input_bytes=(output/"inputs"/(name+".csv")).read_bytes()
            captured_input=_csv_frame(output/"inputs"/(name+".csv"),case,specification["na_token"])
            exact_frame(captured_input,original.reset_index(drop=True),case["kinds"])
            assert hashlib.md5(input_bytes).hexdigest()==old["R"]["input_md5"],"Original R input changed"
            if case.get("expected_error"):
                assert py_record["status"]=="EXPECTED REFUSAL" and old["R"]["status"]=="ERROR"
            else:
                assert py_record["status"]=="EXECUTED",py_record
                expected=_csv_frame(output/"R"/(name+".csv"),case,specification["na_token"])
                exact_frame(frame.reset_index(drop=True),expected,case["kinds"])
        extra=_prepare_extra(output,specification,write_inputs=False)
        extra=_compare_extra(output,specification,extra)
        assert all(value["status"].startswith("PASS") for value in extra.values()),extra
    return dict(status="PASS",R_execution="ARCHIVED ACTUAL EXECUTION",new_R_executions=0,
                cases=len(specification["cases"]),extra=extra,scope=archived["scope"],
                source_hashes_verified=True,captured_R_bytes_verified=True,
                original_provenance=archived.get("cli_provenance"),
                warning="Deterministic Python software replay only; no new R fit, Monte Carlo or uncertainty/Type-I certificate.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--verify-archive",type=Path)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    args=parser.parse_args()
    if args.verify_archive:
        report=verify_archive(args.verify_archive)
        print("MISSING_REFERENCE_ARCHIVE="+json.dumps(report,ensure_ascii=False,allow_nan=False,default=_json_default))
        raise SystemExit(0)
    report=run(args.output,args.protocol)
    print("MISSING_REFERENCE_REPORT="+json.dumps(report,ensure_ascii=False,allow_nan=False,default=_json_default))
    raise SystemExit(0 if report["status"]=="PASS" and report["R_execution"]=="EXECUTED" else 1)
