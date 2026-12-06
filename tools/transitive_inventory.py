"""Repository-wide static import fixed point. Never imports analytical modules or runs fits."""
from __future__ import annotations
import ast,collections,gzip,hashlib,importlib.metadata,json,re,time
from pathlib import Path
class Audit:
 def __init__(self,root):
  self.root=Path(root);self.files={};self.namespaces=set();self.edges=[];self.risks=[];self.external=set();self.errors=[];self.views=[]
  for p in sorted(self.root.rglob("*.py")):
   if any(x in p.parts for x in (".git",".venv","venv","__pycache__","node_modules")):continue
   rel=p.relative_to(self.root);parts=list(rel.with_suffix("").parts)
   if parts[-1]=="__init__":parts.pop()
   name=".".join(parts)
   if name not in self.files or p.name=="__init__.py":self.files[name]=p
   for n in range(1,len(parts)):self.namespaces.add(".".join(parts[:n]))
  self.top={n.split(".")[0]for n in self.files}|{n.split(".")[0]for n in self.namespaces}
 def relative(self,name,level,current):
  p=self.files[current];pkg=current.split(".")if p.name=="__init__.py"else current.split(".")[:-1]
  if level>len(pkg):return None
  return ".".join(pkg[:len(pkg)-level+1]+(name.split(".")if name else[]))
 def resolve(self,name,current=None):
  files=[]
  for i in range(1,len(name.split("."))+1):
   prefix=".".join(name.split(".")[:i]);p=self.files.get(prefix)
   if p is not None and(p.name=="__init__.py"or prefix==name):files.append(prefix)
  if name in self.files or name in self.namespaces:return files,True,"absolute"
  if current:
   pkg=current.rsplit(".",1)[0]if "."in current else""
   sibling=(pkg+"."if pkg else"")+name
   if sibling in self.files:return [sibling],True,"script-local"
  candidates=[n for n in self.files if n.endswith("."+name)]
  if candidates:return sorted(candidates),True,"search-path-candidates"
  return [],False,"unresolved"
 def add(self,source,name,line,kind,context):
  if not name:return False
  targets,exists,mode=self.resolve(name,source)
  if exists:
   for target in targets:self.edges.append(dict(source=source,target=target,line=line,kind=kind,resolution=mode,context=context))
   if mode=="search-path-candidates":self.risks.append(dict(source=source,line=line,kind="repository basename candidates require invocation-path adjudication",expression=name,candidates=targets,confirmed_defect=False))
   if mode=="script-local":self.risks.append(dict(source=source,line=line,kind="script-local import depends on invocation path",expression=name,confirmed_defect=False))
   return True
  if name.split(".")[0]in self.top:
   self.risks.append(dict(source=source,line=line,kind="unresolved repository import",expression=name,context=context,confirmed_defect=False))
  else:self.external.add(name.split(".")[0])
  return False
 def inspect(self,module):
  path=self.files[module]
  try:tree=ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
  except(SyntaxError,UnicodeError)as e:self.errors.append(dict(module=module,error=str(e)));return
  outer=self
  class Visitor(ast.NodeVisitor):
   def __init__(self):self.context=[];self.function="<module>"
   def visit_FunctionDef(self,n):
    old=self.function;self.function=n.name;self.context.append("function:"+n.name);self.generic_visit(n);self.context.pop();self.function=old
   visit_AsyncFunctionDef=visit_FunctionDef
   def visit_If(self,n):
    self.context.append("if:"+ast.unparse(n.test));self.generic_visit(n);self.context.pop()
   def visit_Try(self,n):
    self.context.append("try/optional");self.generic_visit(n);self.context.pop()
   def visit_Import(self,n):
    for a in n.names:outer.add(module,a.name,n.lineno,"import",list(self.context))
   def visit_ImportFrom(self,n):
    base=outer.relative(n.module,n.level,module)if n.level else n.module
    if base is None:outer.risks.append(dict(source=module,line=n.lineno,kind="relative import beyond package root",confirmed_defect=False));return
    found=outer.add(module,base,n.lineno,"from",list(self.context))
    for a in n.names:
     if a.name=="*":outer.risks.append(dict(source=module,line=n.lineno,kind="wildcard export binding",expression=base,confirmed_defect=False));continue
     child=(base+"."if base else"")+a.name
     if child in outer.files or child in outer.namespaces:outer.add(module,child,n.lineno,"from-child",list(self.context))
     elif base in outer.namespaces and base not in outer.files:
      outer.risks.append(dict(source=module,line=n.lineno,kind="unresolved namespace child",expression=child,confirmed_defect=False))
   def visit_Call(self,n):
    name=ast.unparse(n.func);leaf=name.rsplit(".",1)[-1]
    if leaf in("import_module","__import__","run_module","run_path","spec_from_file_location","SourceFileLoader","public_call"):
     literal=n.args[0].value if n.args and isinstance(n.args[0],ast.Constant)and isinstance(n.args[0].value,str)else None
     if leaf=="import_module"and literal and literal.startswith("."):
      outer.risks.append(dict(source=module,line=n.lineno,kind="dynamic relative import requires package argument",expression=ast.unparse(n),confirmed_defect=False))
     elif literal and leaf in("import_module","__import__","run_module","public_call"):outer.add(module,literal,n.lineno,"literal-dynamic:"+leaf,list(self.context))
     else:outer.risks.append(dict(source=module,line=n.lineno,kind="dynamic import/file-loader risk",expression=ast.unparse(n)[:1200],confirmed_defect=False))
    if name in("sys.path.insert","sys.path.append")or leaf in("exec","eval"):
     outer.risks.append(dict(source=module,line=n.lineno,kind="path/code-execution binding risk",expression=ast.unparse(n)[:1200],confirmed_defect=False))
    if path.relative_to(outer.root).parts[0]in("ui","pages")or path.name=="app.py":
     if leaf in("dataframe","table","metric","plotly_chart","pyplot","image","line_chart","bar_chart","altair_chart","download_button"):
      expression=ast.unparse(n.args[0])if n.args else ast.unparse(n)
      key=str(path.relative_to(outer.root))+"|"+self.function+"|"+name+"|"+expression
      outer.views.append(dict(stable_source_id="visible:"+hashlib.sha256(key.encode()).hexdigest()[:20],source=str(path.relative_to(outer.root)),function=self.function,line=n.lineno,call=name,expression=expression[:1200],classification="Existing render/export declaration, not a confirmed defect or certified cell",semantic_output_binding="REQUIRES EXPLICIT SCOPE RECONCILIATION"))
    self.generic_visit(n)
  Visitor().visit(tree)
 def run(self,roots=None):
  if roots is None:roots={n for n,p in self.files.items()if len(p.relative_to(self.root).parts)==1 or p.relative_to(self.root).parts[0]in("core","ui","pages","reports","scripts","validation")}
  roots=set(roots);visited=set();queue=collections.deque(sorted(roots));rounds=0
  while queue:
   batch=list(queue);queue.clear();rounds+=1
   for name in batch:
    if name in visited:continue
    if name not in self.files:continue
    visited.add(name);start=len(self.edges);self.inspect(name)
    for edge in self.edges[start:]:
     if edge["target"]not in visited:queue.append(edge["target"])
  unresolved=[x for x in self.edges if x["target"]not in visited];assert not unresolved
  graph={n:set()for n in visited}
  for e in self.edges:graph[e["source"]].add(e["target"])
  visible_modules={n for n,p in self.files.items()if n in visited and(p.relative_to(self.root).parts[0]in("ui","pages")or p.name=="app.py")}
  routes={}
  for start in sorted(visible_modules):
   seen=set();todo=[start]
   while todo:
    n=todo.pop()
    if n in seen:continue
    seen.add(n);todo.extend(graph.get(n,set())-seen)
   routes[str(self.files[start].relative_to(self.root))]=sorted(n for n in seen if n.startswith(("core.","validation.")))
  hashes={str(self.files[n].relative_to(self.root)):hashlib.sha256(self.files[n].read_bytes()).hexdigest()for n in sorted(visited)}
  return dict(schema="transitive-import-fixed-point-v1",repository_fixed_point_complete=not self.errors,fixed_point_rounds=rounds,root_count=len(roots),visited_python_files=len(visited),source_hashes=hashes,edges=self.edges,unvisited_resolved_targets=unresolved,parse_errors=self.errors,external_top_level_imports=sorted(self.external),dynamic_and_binding_risks=self.risks,confirmed_software_defects=[],user_visible_declarations=self.views,transitive_routes=routes,rule="Risks and source candidates are not confirmed defects or certificates. Static closure is not semantic statistical validation.")
def distributions(external):
 from packaging.requirements import Requirement
 from packaging.utils import canonicalize_name
 mapping=importlib.metadata.packages_distributions();queue=collections.deque(sorted({d for m in external for d in mapping.get(m,[])}));seen={};missing=[]
 while queue:
  name=canonicalize_name(queue.popleft())
  if name in seen:continue
  try:d=importlib.metadata.distribution(name)
  except importlib.metadata.PackageNotFoundError:missing.append(name);continue
  requires=[]
  for text in d.requires or[]:
   try:r=Requirement(text)
   except Exception:continue
   if r.marker and not r.marker.evaluate({"extra":""}):continue
   child=canonicalize_name(r.name);requires.append(dict(name=child,specifier=str(r.specifier)));queue.append(child)
  seen[name]=dict(version=d.version,requires=requires)
 return dict(installed_distribution_fixed_point=seen,missing_required_distributions=sorted(set(missing)),boundary="Distribution metadata recursively traversed; third-party source AST/C/R internals are versioned reference boundaries, not falsely called repository AST coverage")
def reconcile(root,audit):
 root=Path(root);here=root/"validation/global_output_closure"
 historical=json.loads((here/"MASTER_INVENTORY.json").read_text());expanded=json.loads((here/"MASTER_EXPANDED_INVENTORY.json").read_text())
 ids=[x["cell_id"]for x in historical["cells"]];assert len(ids)==len(set(ids))==699
 evidence=[]
 for c in historical["cells"]:
  path=c.get("evidence","");exists=(root/path).is_file()
  evidence.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],status=c["after"],evidence=path,evidence_exists=exists,availability_scope=c.get("availability_scope"),reference_state="PRESERVE EXISTING STATUS; no automatic promotion"))
 with gzip.open(here/"MASTER_PLATFORM_SOURCE_INVENTORY.json.gz","rt")as f:old=json.load(f)
 return dict(historical_total=699,historical_counts=historical["counts_after"],expanded_qualified_records=expanded["qualified_scope_records"],source_candidates_preexisting=old["source_candidate_count"],candidates_are_defects=False,evidence_links=evidence,missing_literal_evidence_paths=[e for e in evidence if not e["evidence_exists"]],expanded_records=expanded["records"],visible_declaration_count=len(audit["user_visible_declarations"]),semantic_reconciliation_complete=False,remaining="Dynamic table/model scopes require explicit evidence/production contracts; none silently omitted or automatically certified.",platform_exhaustive=False)
if __name__=="__main__":
 root=Path(__file__).resolve().parents[1];out=root/"validation-output/master/second_transitive";out.mkdir(parents=True,exist_ok=True);start=time.process_time()
 result=Audit(root).run();result["external_distributions"]=distributions(result["external_top_level_imports"]);result["reconciliation"]=reconcile(root,result)
 (out/"TRANSITIVE_INVENTORY.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
 summary={k:v for k,v in result.items()if k not in("source_hashes","edges","user_visible_declarations","transitive_routes","external_distributions","reconciliation","dynamic_and_binding_risks")}
 summary.update(edges=len(result["edges"]),dynamic_and_binding_risk_count=len(result["dynamic_and_binding_risks"]),visible_declarations=len(result["user_visible_declarations"]),historical_counts=result["reconciliation"]["historical_counts"],source_candidates_are_defects=False,CPU_seconds=time.process_time()-start)
 (out/"SUMMARY.json").write_text(json.dumps(summary,indent=2));print("SECOND_TRANSITIVE_SUMMARY="+json.dumps(summary))
 assert result["repository_fixed_point_complete"],result["parse_errors"]
