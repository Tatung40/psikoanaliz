import json
from pathlib import Path
from tools.transitive_inventory import Audit
def put(root,path,text):
 p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
def test_fixed_point_includes_relative_namespace_transitive_and_cycle(tmp_path):
 put(tmp_path,"app.py","from core import first\n")
 put(tmp_path,"core/first.py","from validation.ns import second\n")
 put(tmp_path,"validation/ns/second.py","from . import third\n")
 put(tmp_path,"validation/ns/third.py","from core import first\nVALUE=1\n")
 a=Audit(tmp_path).run({"app"})
 assert a["repository_fixed_point_complete"]and a["visited_python_files"]==4
 assert a["fixed_point_rounds"]>=3 and not a["unvisited_resolved_targets"]
 assert any(x["source"]=="validation.ns.second"and x["target"]=="validation.ns.third"for x in a["edges"])
 assert not[x for x in a["dynamic_and_binding_risks"]if x["kind"]=="unresolved namespace child"]
def test_literal_dynamic_import_is_traversed_but_nonliteral_is_not_certified(tmp_path):
 put(tmp_path,"app.py","import importlib\nimportlib.import_module('core.impl')\nimportlib.import_module(module_name)\n")
 put(tmp_path,"core/impl.py","ANSWER=42\n")
 a=Audit(tmp_path).run({"app"})
 assert a["visited_python_files"]==2
 assert any(x["kind"].startswith("literal-dynamic")for x in a["edges"])
 assert any(x["kind"]=="dynamic import/file-loader risk"and not x["confirmed_defect"]for x in a["dynamic_and_binding_risks"])
 assert not a["confirmed_software_defects"]
def test_from_module_attribute_is_not_invented_missing_module(tmp_path):
 put(tmp_path,"app.py","from core.impl import Result\n")
 put(tmp_path,"core/impl.py","class Result:pass\n")
 a=Audit(tmp_path).run({"app"})
 assert not[x for x in a["dynamic_and_binding_risks"]if "unresolved"in x["kind"]]
def test_missing_internal_is_explicit_risk_not_automatic_defect(tmp_path):
 put(tmp_path,"app.py","import core.missing\n")
 put(tmp_path,"core/existing.py","VALUE=1\n")
 a=Audit(tmp_path).run({"app"})
 assert any(x["kind"]=="unresolved repository import"for x in a["dynamic_and_binding_risks"])
 assert a["confirmed_software_defects"]==[]
