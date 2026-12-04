"""Batch3 evidence and real first-click SEE exports/replay. No new scientific fits."""
import io,json,hashlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"validation/global_output_batch3"
def read(name):return json.loads((BASE/name).read_text())
def test_exact_inventory_and_all_101_inferential_cells():
 old=json.loads((ROOT/"validation/global_output_batch2/INVENTORY.json").read_text())
 tri=read("INFERENTIAL_TRIAGE.json");num=read("NUMERICAL_TRIAGE.json");new=read("INVENTORY.json")
 key=lambda c:tuple(c[k]for k in("module","model","estimator","data_condition","output"))
 assert {tuple(c["key"])for c in tri["cells"]}=={key(c)for c in old["cells"]if c["after"]=="REQUIRES INFERENTIAL VALIDATION"}
 assert len(tri["cells"])==101 and sum(tri["counts_by_mechanism"].values())==101
 assert {tuple(c["key"])for c in num["cells"]}=={key(c)for c in old["cells"]if c["after"]=="REQUIRES NUMERICAL VALIDATION"}
 assert len(new["cells"])==len({key(c)for c in new["cells"]})==699
 assert new["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
 assert new["platform_exhaustive"]is False and new["global_avoidable_withholding_count"]is None
 assert tri["existing_sufficient_evidence"]==0
def test_prospective_reference_and_production_see():
 from core.equating_uncertainty import eg_linear_see
 evidence=read("SEE_EVIDENCE.json");assert evidence["passed"]and evidence["item_calibrations"]==evidence["Monte_Carlo"]==0
 assert evidence["protocol_commit"]=="c2ec023fb142d6a26e3e47b99f90d507e6a9ef3e"
 for name,ref in evidence["reference"]["fixtures"].items():
  assert hashlib.sha256((ROOT/"validation/equating/fixtures"/(name+".csv")).read_bytes()).hexdigest()==evidence["fixtures"][name]["input_sha256"]
  np.testing.assert_allclose(eg_linear_see(ref["fx"],ref["fy"]),ref["SEE"],rtol=0,atol=1e-9)
  assert evidence["fixtures"][name]["SEE_max"]<=1e-9
@pytest.mark.parametrize("bad",[[1.2,3],[0,0],[1,0],[1,-1],[1,float("nan")]])
def test_see_rejects_invalid_counts_without_clipping(bad):
 from core.equating_uncertainty import eg_linear_see
 with pytest.raises(ValueError):eg_linear_see(bad,[3,4])
def test_see_not_applied_to_paired_single_group():
 from ui.equating_view import ctt_compute
 df=pd.read_csv(ROOT/"validation/equating/fixtures/ctt_sg.csv")
 r=ctt_compute(df,"SG","linear",None,None,None,20,20,None)
 assert "SEE (analitik, EG)"not in r["tables"]["Puan dönüşüm tablosu"]
def test_actual_first_click_see_exports_cache_and_offline_replay(tmp_path):
 from streamlit.testing.v1 import AppTest
 import ui.equating_view as V
 from core.reproducible import begin,finish
 from tests.test_equating_replay_lifecycle import replay
 at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120)
 at.session_state["nav_page"]="Test Eşitleme: KTK";at.run()
 at.selectbox(key="eq_ctt_type_EG").set_value("linear").run()
 at.button(key="eq_ctt_run").click().run()
 assert not at.exception,[x.value for x in at.exception]
 entry=at.session_state[V.KEY]["Test Eşitleme: KTK"]
 tab=entry["result"]["tables"]["Puan dönüşüm tablosu"];col="SEE (analitik, EG)"
 assert col in tab and np.isfinite(tab[col]).all()
 assert not any("GA alt"in c or "GA üst"in c for c in tab)
 bundle=entry["bundle"]
 from docx import Document
 doc=Document(io.BytesIO(bundle["docx"]))
 assert any(col==cell.text for table in doc.tables for row in table.rows for cell in row.cells)
 xlsx=pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Puan dönüşüm tablosu")
 np.testing.assert_allclose(xlsx[col],tab[col],rtol=0,atol=1e-12)
 assert col.encode()in bundle["csv"]
 with zipfile.ZipFile(io.BytesIO(bundle["zip"]))as z:
  assert z.read("sonuclar.csv")==bundle["csv"]and z.read("sonuclar.xlsx")==bundle["xlsx"]
 assert {"repro_py","repro_zip"}<={b.key for b in at.get("download_button")}
 # Rerun uses identical cached result/bundle, not a second analysis.
 at.run();assert not at.exception
 assert at.session_state[V.KEY]["Test Eşitleme: KTK"]["bundle"]["docx"]is bundle["docx"]
 # Genuine public producer, replayed outside repository with numerical table equality.
 rec=begin("SEE replay")
 try:r=V.ctt_compute(pd.read_csv(ROOT/"validation/equating/fixtures/ctt_eg.csv"),"EG","linear",None,None,None,20,25,None)
 finally:finish()
 assert not rec.errors
 idx=next(i for i,c in enumerate(rec.calls)if c["function"]=="ctt_compute")
 tail='import json\njson.dump(results['+str(idx)+']["tables"]["Puan dönüşüm tablosu"].to_dict("list"),open("actual.json","w"),ensure_ascii=False)\n'
 replay(rec,tmp_path,tail)
 actual=json.loads((tmp_path/"actual.json").read_text())
 np.testing.assert_allclose(actual[col],r["tables"]["Puan dönüşüm tablosu"][col],rtol=0,atol=1e-12)
