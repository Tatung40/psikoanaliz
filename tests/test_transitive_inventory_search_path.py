
def test_path_modified_bare_import_keeps_all_candidates_transitively(tmp_path):
 from tools.transitive_inventory import Audit
 (tmp_path/"app.py").write_text("import compare")
 (tmp_path/"validation/a").mkdir(parents=True);(tmp_path/"validation/b").mkdir(parents=True)
 (tmp_path/"validation/a/compare.py").write_text("from . import helper")
 (tmp_path/"validation/a/helper.py").write_text("from validation.b import compare")
 (tmp_path/"validation/b/compare.py").write_text("VALUE=1")
 r=Audit(tmp_path).run({"app"})
 assert r["visited_python_files"]==4 and "compare"not in r["external_top_level_imports"]
 assert {e["target"]for e in r["edges"]if e["source"]=="app"}=={"validation.a.compare","validation.b.compare"}
 assert any(x["kind"].startswith("repository basename")and not x["confirmed_defect"]for x in r["dynamic_and_binding_risks"])
 assert not r["unvisited_resolved_targets"]
