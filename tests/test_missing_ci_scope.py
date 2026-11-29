"""No numerical studies: exact-tree CI routing and preservation of existing gates."""
from pathlib import Path
import subprocess

import pytest

from validation.missing_data_completion.ci_scope import changed_paths, main, select_scope


@pytest.mark.parametrize("paths", [
    ["core/missing_imputation.py"],
    ["core/missing_advisor.py", "tests/test_missing_advisor_nominal.py"],
    ["core/missing_imputation.py", "tests/test_missing_imputation_contract.py",
     "validation/missing_data_completion/PROTOCOL.json",
     "validation/missing_data_completion/ci_scope.py",
     ".github/workflows/missing-irt-validation.yml"],
    ["pages/90_Kayip_Veri_Analizi_ve_Atama.py", "tests/test_missing_ci_scope.py"],
])
def test_pure_missing_keeps_references_but_does_not_repeat_unrelated_irt_campaigns(paths):
    decision = select_scope("pull_request", paths)
    assert decision["run_irt_campaigns"] is False
    assert decision["paths"] == sorted(set(paths))


@pytest.mark.parametrize("path", [
    "core/irt_missing_mml.py",
    "core/irt_python_mirt_adapter.py",
    "core/irt_python_mirt_parameters.py",
    "core/irt_library_diagnostics.py",
    "tests/test_irt_missing_mml.py",
    "validation/known_truth_irt_recovery.py",
    "validation/python_mirt_parameter_recovery.py",
    "app.py",
    "core/unrecognised_estimator.py",
    "validation/unrelated_scientific_protocol.json",
])
def test_irt_or_unknown_change_cannot_hide_among_missing_changes(path):
    assert select_scope("pull_request", ["core/missing_imputation.py", path])["run_irt_campaigns"] is True


def test_manual_unknown_event_and_empty_change_never_skip_existing_campaigns(tmp_path):
    assert select_scope("workflow_dispatch", [])["run_irt_campaigns"] is True
    assert select_scope("push", ["core/missing_imputation.py"])["run_irt_campaigns"] is True
    assert select_scope("pull_request", [])["run_irt_campaigns"] is True
    output = tmp_path / "github-output"
    output.write_text("other_step_output=preserved\n")
    result = main(["--event", "workflow_dispatch", "--github-output", str(output)])
    assert result["run_irt_campaigns"] is True
    assert output.read_text() == "other_step_output=preserved\nrun_irt_campaigns=true\n"


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repository"
    repo.mkdir()
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True).stdout.strip()
    git("init", "-q", "--initial-branch=main")
    git("config", "user.name", "CI routing fixture")
    git("config", "user.email", "ci-fixture@example.invalid")
    git("config", "commit.gpgsign", "false")
    def commit(files):
        for name, text in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "--all")
        git("-c", "core.hooksPath=/dev/null", "commit", "-qm", "fixture")
        return git("rev-parse", "HEAD")
    base = commit({"core/irt_python_mirt_adapter.py": "# original estimator\n",
                   "core/missing_imputation.py": "# original imputation\n"})
    return repo, git, commit, base


def test_tree_comparison_ignores_worktree_and_detects_unusual_paths(git_repo):
    repo, git, commit, base = git_repo
    head = commit({"core/missing_imputation.py": "# corrected imputation\n"})
    (repo / "core/irt_python_mirt_adapter.py").write_text("# uncommitted, not a PR change\n")
    assert changed_paths(base, head, repo) == ["core/missing_imputation.py"]
    assert not select_scope("pull_request", changed_paths(base, head, repo))["run_irt_campaigns"]
    unusual = "validation/other evidence\nwith newline.json"
    later = commit({unusual: "{}\n"})
    assert unusual in changed_paths(head, later, repo)  # no line/space splitting
    assert select_scope("pull_request", changed_paths(head, later, repo))["run_irt_campaigns"]


def test_exact_base_and_head_trees_not_merge_base(git_repo):
    repo, git, commit, original = git_repo
    pr_head = commit({"core/missing_imputation.py": "# missing-only branch\n"})
    git("checkout", "--detach", original)
    current_base = commit({"core/irt_python_mirt_adapter.py": "# new main estimator\n"})
    # A triple-dot comparison would see only the missing change and miss the
    # estimator difference between the actual current base and PR trees.
    assert git("diff", "--name-only", current_base + "..." + pr_head) == "core/missing_imputation.py"
    paths = changed_paths(current_base, pr_head, repo)
    assert paths == ["core/irt_python_mirt_adapter.py", "core/missing_imputation.py"]
    assert select_scope("pull_request", paths)["run_irt_campaigns"]


def test_renaming_irt_source_to_missing_path_still_runs_full_pipeline(git_repo):
    repo, git, commit, base = git_repo
    git("mv", "core/irt_python_mirt_adapter.py", "core/missing_moved.py")
    head = commit({})
    paths = changed_paths(base, head, repo)
    assert paths == ["core/irt_python_mirt_adapter.py", "core/missing_moved.py"]
    assert select_scope("pull_request", paths)["run_irt_campaigns"]


def test_bad_or_unavailable_comparison_fails_visibly(git_repo):
    repo, git, commit, base = git_repo
    for invalid in ("", "HEAD", "--output=/tmp/not-allowed", base + "\n"):
        with pytest.raises(ValueError):
            changed_paths(invalid, base, repo)
    with pytest.raises(subprocess.CalledProcessError):
        changed_paths("f" * 40, base, repo)


def test_workflow_retains_all_original_gates_and_manual_pipeline():
    source = (Path(__file__).resolve().parents[1] / ".github/workflows/missing-irt-validation.yml").read_text()
    blocks = {}
    for part in source.split("      - name: ")[1:]:
        blocks[part.splitlines()[0]] = part
    gated = (
        "Run independent known-truth parameter recovery",
        "Run 3PL and 4PL sample-size sensitivity",
        "Validate sensitivity experiment integrity",
        "Upload 3PL and 4PL sensitivity report",
        "Upload known-truth recovery report",
        "Generate fixed-seed Python mirt simulation stability report",
        "Upload simulation stability report",
    )
    for name in gated:
        assert "if: steps.scope.outputs.run_irt_campaigns == 'true'" in blocks[name]
    for name in (
        "Execute every missing-data and IRT numerical gate",
        "Compile Streamlit app and verify static UI contracts",
        "Audit retired IRT import dependencies",
        "Verify known-truth simulation generator",
        "Inspect real Python mirt fit-object structure",
    ):
        assert "\n        if:" not in blocks[name]
    original_tests = (
        "test_missing_imputation.py", "test_missing_decision.py",
        "test_irt_binary_navigation.py", "test_irt_library_model_smoke.py",
        "test_irt_library_curves.py", "test_irt_library_parameter_mapping.py",
        "test_irt_library_diagnostics.py", "test_irt_python_mirt_parameters.py",
        "test_irt_library_only_controls.py", "test_irt_python_mirt_adapter.py",
    )
    assert all("tests/" + file in blocks["Execute every missing-data and IRT numerical gate"] for file in original_tests)
    integrity = blocks["Validate sensitivity experiment integrity"]
    assert "len(report['runs']) == 12" in integrity
    assert "len(groups) == 6" in integrity
    assert "g['attempted'] == 2" in integrity
    assert "workflow_dispatch:" in source and "fetch-depth: 2" in source
    assert 'git fetch --no-tags --depth=1 origin "$BASE_SHA" "$HEAD_SHA"' in source
    assert "actions: write" not in source and "contents: write" not in source
    assert "setup-r-dependencies" not in source  # independent reference uses native base R only
    assert "compare.py --output validation-output/missing-completion" in source
    assert "if: always()" in blocks["Upload complete missing-data reference evidence even on failure"]

def test_pre_reference_failure_still_has_retained_diagnostics_and_no_false_execution_claim():
    source = (Path(__file__).resolve().parents[1] / ".github/workflows/missing-irt-validation.yml").read_text()
    assert source.index("Retain pre-reference status") < source.index("Install numerical dependencies")
    assert "NOT EXECUTED: reference setup/tests have not completed." in source
    assert "REQUESTED / RESULT UNKNOWN" in source
    assert "MISSING_REFERENCE_REPORT=" in source and "MISSING_REFERENCE_UNAVAILABLE=" in source
    assert "Canonical reference report missing" in source
    assert "tests/test_missing_gaussian.py" in source and "tests/test_missing_regression.py" in source


def test_only_literal_user_guide_text_is_documentation_not_an_irt_change(git_repo):
    from validation.missing_data_completion.ci_scope import app_manual_only
    repo,git,commit,original=git_repo
    code='import streamlit as st\nselected_page="x"\nthreshold=1e-5\nif selected_page=="12. Kullanım Kılavuzu":\n    st.markdown("Old guide")\n'
    base=commit({"app.py":code})
    head=commit({"app.py":code.replace("Old guide","New missing-data guide")})
    assert app_manual_only(base,head,repo)
    assert not select_scope("pull_request",["app.py","core/missing_imputation.py"],manual_only_app=True)["run_irt_campaigns"]
    changed=commit({"app.py":code.replace("threshold=1e-5","threshold=1e-3")})
    assert not app_manual_only(head,changed,repo)
    assert select_scope("pull_request",["app.py"],manual_only_app=False)["run_irt_campaigns"]
