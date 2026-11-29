"""Route unchanged scientific campaigns by exact committed paths, never outcomes.

Pure missing-data changes keep all software/numerical gates and independent
base-R references. Existing IRT campaigns run on manual dispatch and any IRT
or unrecognised change. This is a cost selector, not a statistical gate.
"""
import argparse
import ast
import fnmatch
import json
import os
from pathlib import Path
import re
import subprocess

MISSING_ONLY = (
    "core/missing_*.py",
    "validation/REPRODUCIBLE_ANALYSIS_INVENTORY.json",
    "ui/missing_completion_view.py",
    "reports/missing_data_report.py",
    "tests/test_missing_*.py",
    "validation/missing_data_completion/*",
    "pages/90_Kayip_Veri_Analizi_ve_Atama.py",
    ".github/workflows/missing-irt-validation.yml",
)
_SHA = re.compile(r"^[0-9a-fA-F]{40}$")


def changed_paths(base, head, repository="."):
    """Direct base-tree vs head-tree comparison, not triple-dot/merge-base.

    --no-renames keeps both old and new paths, so moving an IRT source into a
    missing-data path cannot disguise the original IRT-source deletion.
    NUL delimiters preserve spaces/newlines; worktree edits are irrelevant.
    """
    if not _SHA.fullmatch(base or "") or not _SHA.fullmatch(head or ""):
        raise ValueError("Exact 40-character base/head commit SHAs are required")
    result = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-renames",
         "--no-color", "--name-only", "-z", base, head, "--"],
        cwd=repository, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return sorted({os.fsdecode(path) for path in result.stdout.split(b"\0") if path})


def app_manual_only(base, head, repository="."):
    """Only literal guide prose may bypass unrelated IRT campaigns."""
    if not _SHA.fullmatch(base or "") or not _SHA.fullmatch(head or ""):
        return False
    dumps=[]
    for commit in (base,head):
        code=subprocess.run(["git","show",commit+":app.py"],cwd=repository,check=True,
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout.decode()
        try:tree=ast.parse(code)
        except SyntaxError:return False
        found=False
        for node in ast.walk(tree):
            if not isinstance(node,ast.If):continue
            test=node.test
            if not (isinstance(test,ast.Compare) and isinstance(test.left,ast.Name) and test.left.id=="selected_page"
                    and len(test.ops)==1 and isinstance(test.ops[0],ast.Eq)
                    and len(test.comparators)==1 and isinstance(test.comparators[0],ast.Constant)
                    and test.comparators[0].value=="12. Kullanım Kılavuzu"):continue
            for statement in node.body:
                for call in ast.walk(statement):
                    if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                        and isinstance(call.func.value,ast.Name) and call.func.value.id=="st"
                        and call.func.attr=="markdown" and call.args
                        and isinstance(call.args[0],ast.Constant) and isinstance(call.args[0].value,str)):
                        call.args[0].value="<GUIDE PROSE>";found=True
        if not found:return False
        dumps.append(ast.dump(tree,include_attributes=False))
    return dumps[0]==dumps[1]


def select_scope(event, paths, manual_only_app=False):
    """Unknown paths and empty comparisons conservatively retain the full run."""
    paths = sorted(set(paths))
    if event == "workflow_dispatch":
        full, reason = True, "Manual dispatch preserves the full existing pipeline"
    elif event != "pull_request":
        full, reason = True, "Unknown event conservatively preserves the full pipeline"
    elif not paths:
        full, reason = True, "Empty comparison cannot establish a missing-only change"
    elif all((path=="app.py" and manual_only_app) or any(fnmatch.fnmatchcase(path, pattern) for pattern in MISSING_ONLY) for path in paths):
        full, reason = False, "Only missing-data sources/tests/evidence and their workflow changed"
    else:
        full, reason = True, "IRT-related or unrecognised paths require existing IRT campaigns"
    return dict(event=event, run_irt_campaigns=full, reason=reason, paths=paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--head", default="")
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)
    # No lookup is needed to preserve the full manually requested pipeline.
    paths = changed_paths(args.base, args.head) if args.event == "pull_request" else []
    manual_only = "app.py" in paths and app_manual_only(args.base,args.head)
    decision = select_scope(args.event, paths,manual_only_app=manual_only)
    decision["manual_only_app"]=manual_only
    decision.update(base=args.base, head=args.head)
    if args.github_output:
        with args.github_output.open("a") as handle:
            handle.write("run_irt_campaigns=" + str(decision["run_irt_campaigns"]).lower() + "\n")
    print(json.dumps(decision, ensure_ascii=False, sort_keys=True))
    return decision


if __name__ == "__main__":
    main()
