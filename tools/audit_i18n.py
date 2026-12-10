"""Conservative static coverage report; unresolved strings are never counted as translated."""
import ast,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
catalog=json.loads((ROOT/"ui/locales/messages.json").read_text())
known={v for row in catalog.values() for v in row.values()}
OUTPUTS={"title","header","subheader","caption","markdown","write","warning","error","info","success",
         "button","download_button","selectbox","multiselect","radio","checkbox","toggle","slider",
         "number_input","text_input","text_area","file_uploader","expander","popover","tabs",
         "metric","set_xlabel","set_ylabel","set_title","suptitle"}
def audit():
    found=[]
    for path in [ROOT/"app.py",*sorted((ROOT/"ui").glob("*.py")),*sorted((ROOT/"reports").glob("*.py")),*sorted((ROOT/"core").glob("*.py"))]:
        tree=ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call):continue
            name=node.func.attr if isinstance(node.func,ast.Attribute) else ""
            if name not in OUTPUTS:continue
            values=list(node.args[:1])+[k.value for k in node.keywords if k.arg in ("label","body","help")]
            for value in values:
                if isinstance(value,ast.Constant) and isinstance(value.value,str) and value.value.strip():
                    found.append({"path":str(path.relative_to(ROOT)),"line":value.lineno,"source":value.value,"catalogued":value.value in known})
                elif isinstance(value,ast.JoinedStr):
                    found.append({"path":str(path.relative_to(ROOT)),"line":value.lineno,"source":ast.get_source_segment(path.read_text(encoding="utf-8"),value),"catalogued":False,"dynamic":True})
    return {"status":"INCOMPLETE" if any(not x["catalogued"] for x in found) else "STATIC_CANDIDATES_CATALOGUED",
            "limitation":"Static candidates only; table schemas, runtime errors, charts, document/export content and actual localization wiring require explicit review. Catalog presence alone is not integration proof.",
            "candidates":found}
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true");args=parser.parse_args()
    result=audit()
    pathlib.Path("i18n-coverage.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"candidates":len(result["candidates"]),"unresolved":sum(not x["catalogued"] for x in result["candidates"])}))
    if args.check and result["status"]=="INCOMPLETE":raise SystemExit(1)
