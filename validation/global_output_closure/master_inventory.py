"""Source-complete inventory discovery, not automatic scientific certification."""
import ast,hashlib,json,re,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"validation-output/master/inventory"
FAMILIES={"ctt":("ctt","item_analysis","reliability","test_statistics"),"MFRM":("mfrm",),"GTheory":("generalizability",),"equating":("equating","linking"),"DIF":("dif",),"dimensionality":("dimensionality","factor_"),"missing":("missing",),"multiple_group":("irt_mg",),"local_dependence":("q3","local_fit"),"distractors":("distractor",),"MIRT":("mirt","multidim"),"IRT":("irt","rasch","polytomous")}
def _enclosing_function(functions,line):
 matches=[f for f in functions if f.lineno<=line<=getattr(f,"end_lineno",f.lineno)]
 return min(matches,key=lambda f:getattr(f,"end_lineno",f.lineno)-f.lineno)if matches else None
def inventory():
 historical=json.loads((ROOT/"validation/mega_scientific_closure_iii/INVENTORY.json").read_text())
 assert historical["total_cells"]==699
 modules=[];candidates=[];parse_errors=[]
 source_paths=set(ROOT.glob("*.py"))
 for folder in ("core","ui","pages","reports","scripts"):
  source_paths.update(p for p in (ROOT/folder).rglob("*")if p.is_file())
 for path in sorted(source_paths):
  if True:
   if not path.is_file()or path.suffix not in(".py",".R",".json"):continue
   rel=str(path.relative_to(ROOT));src=path.read_text(encoding="utf-8");family=next((k for k,v in FAMILIES.items()if any(t in path.stem.lower()for t in v)),"shared")
   rec=dict(path=rel,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),family=family,functions=[],declarations=[],selectors=[],render_calls=[],exports=[],evidence_candidates=[],semantic_review_required=True)
   if path.suffix==".py":
    try:tree=ast.parse(src)
    except SyntaxError as e:parse_errors.append(dict(path=rel,error=str(e)));modules.append(rec);continue
    function_nodes=[n for n in ast.walk(tree)if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    for node in ast.walk(tree):
     if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
      rec["functions"].append(dict(name=node.name,line=node.lineno))
      for child in ast.walk(node):
       if isinstance(child,ast.Dict) and _enclosing_function(function_nodes,child.lineno) is node:
        strings=[x.value for x in child.keys if isinstance(x,ast.Constant)and isinstance(x.value,str)]
        # Existing literal keys only; never cartesian products/model inventions.
        if any(x in strings for x in("tables","metadata","Parameters","Summary","components","coefficients")):
         for key in strings:
          candidates.append(dict(id=rel+"|"+node.name+"|"+key,source=rel,line=child.lineno,function=node.name,output_key=key,family=family,numerical_status="UNREVIEWED",inferential_status="UNREVIEWED",production_status="SOURCE_DECLARED",scope="Actual literal declaration; dynamic scopes must be reviewed",R_reference=None))
     if isinstance(node,(ast.Assign,ast.AnnAssign,ast.Return)):
      val=getattr(node,"value",None);owner=_enclosing_function(function_nodes,getattr(node,"lineno",0));func=owner.name if owner else "<module>"
      keys=[];kind=None
      if isinstance(val,ast.Dict):keys=[k.value for k in val.keys if isinstance(k,ast.Constant)and isinstance(k.value,str)];kind="literal_dict"
      targets=getattr(node,"targets",[getattr(node,"target",None)])
      for target in targets:
       if isinstance(target,ast.Subscript)and isinstance(target.slice,ast.Constant)and isinstance(target.slice.value,str):keys.append(target.slice.value);kind="assigned_output_key"
      if isinstance(val,ast.Call):
       if any(z in ast.unparse(val.func)for z in("DataFrame","from_dict"))and val.args and isinstance(val.args[0],ast.Dict):keys.extend(k.value for k in val.args[0].keys if isinstance(k,ast.Constant)and isinstance(k.value,str));kind="literal_table_columns"
      for key in keys:
       candidates.append(dict(id=rel+"|"+func+"|"+key,source=rel,line=node.lineno,function=func,output_key=key,family=family,numerical_status="UNREVIEWED",inferential_status="UNREVIEWED",production_status="SOURCE_DECLARED",declaration_kind=kind,scope="Actual literal declaration; not a fabricated model/estimator cross product",R_reference=None))
     if isinstance(node,ast.Call):
      call=ast.unparse(node.func)
      if any(k in call for k in("selectbox","radio","multiselect")):
       rec["selectors"].append(dict(line=node.lineno,expression=ast.unparse(node)[:1800]))
      if any(k in call for k in("plot","chart","figure","heatmap","download_button","to_csv","to_excel","to_docx","zipfile")):
       rec["render_calls"].append(dict(line=node.lineno,call=call))
       if any(k in call for k in("download","csv","excel","docx","zip")):rec["exports"].append(dict(line=node.lineno,call=call))
   if path.suffix==".R":
    rec["declarations"]=[dict(symbol=m.group(1),kind="actual_R_assignment")for m in re.finditer(r"(?m)^([A-Za-z][A-Za-z0-9_.]*)\s*<-",src)]
    rec["R_APIs"]=sorted(set(re.findall(r"\b[A-Za-z][A-Za-z0-9.]*::[A-Za-z][A-Za-z0-9_.]*",src)))
   rec["evidence_candidates"]=sorted(set(re.findall(r"validation/[A-Za-z0-9_./-]+",src)))
   modules.append(rec)
 unique={x["id"]:x for x in candidates}
 registry=[]
 for p in sorted((ROOT/"validation").rglob("*")):
  if p.is_file()and p.suffix in(".json",".md")and not p.name.startswith("INVENTORY")and any(k in p.name.upper()for k in("EVIDENCE","CERTIFICATION","REPORT","PROTOCOL")):
   registry.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 return dict(schema="production-source-census-v2",baseline="166873ab36dac123c62d9993dc75dd216d3d1f93",platform_exhaustive=False,source_file_coverage_complete=not parse_errors,source_discovery_roots=["root*.py","core","ui","pages","reports","scripts"],semantic_scope_review_complete=False,source_candidate_unclassified=len(unique),historical699_independent_denominator=True,historical699_counts=historical["counts_after"],historical699_total=699,expanded_reviewed_output_cells=0,source_candidate_count=len(unique),source_candidates=list(unique.values()),modules=modules,parse_errors=parse_errors,evidence_registry=registry,rule="Source completeness is not semantic/output-cell completeness. Unreviewed entries are NOT certificates or recovered cells. Historical699 denominator never silently enlarged.",classification_corrections=dict(ML_prior_defect="Not applicable without prior terms",Raju="IRT-based DIF; not observed-score matching",missing_calibration="Separate numerical support from interval coverage",singular_variance="Assess projected covariance kernel rank independently of boundaryzero",uncertainty="Separate posterior curvature SD, sampling SE, confidence coverage"))
if __name__=="__main__":
 start=time.process_time();d=inventory();OUT.mkdir(parents=True,exist_ok=True);(OUT/"PLATFORM_INVENTORY.json").write_text(json.dumps(d,indent=2))
 summary={k:v for k,v in d.items()if k not in("source_candidates","modules","evidence_registry")}
 summary.update(source_modules=len(d["modules"]),evidence_files=len(d["evidence_registry"]),CPU_seconds=time.process_time()-start)
 (OUT/"SUMMARY.json").write_text(json.dumps(summary,indent=2));print("MASTER_INVENTORY="+json.dumps(summary))
 if d["parse_errors"]:raise SystemExit("Source parse failures; preserve partial inventory.")
