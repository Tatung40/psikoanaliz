"""First-run recorder contract: a report/chart module first imported inside the first click run must be
recorded in that same run (no second calculation click). Fresh interpreters model a cold server."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(code):
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


def test_report_module_first_imported_during_active_run_is_instrumented():
    line = _run(
        "import sys;sys.path.insert(0,'.')\n"
        "assert 'reports.irt_b14_report' not in sys.modules\n"
        "import ui.reproducible_capture as rc\n"
        "rc.begin('probe',{})\n"
        "import ui.irt_b14_view as v, reports.irt_b14_report as r\n"
        "names=sorted(rc.REPORT_COMPUTATIONS['reports.irt_b14_report'])\n"
        "ok=all(getattr(getattr(r,n),'__repro_recorded__',False) for n in names)\n"
        "ok=ok and all(getattr(getattr(v,n),'__repro_recorded__',False) for n in ('quality_report','report_tables','guided_report','interpretation_audit'))\n"
        "print(ok)")
    assert line == "True"


def test_first_run_late_report_call_is_recorded_exactly_once():
    line = _run(
        "import sys;sys.path.insert(0,'.')\n"
        "import numpy as np,pandas as pd\n"
        "import ui.reproducible_capture as rc\n"
        "r=rc.begin('probe',{})\n"
        "import reports.irt_b14_report as b14\n"
        "df=pd.DataFrame(np.random.default_rng(1).integers(0,3,(40,4)),columns=list('ABCD'))\n"
        "b14.category_frequencies(df,list(df.columns))\n"
        "print(sum(c['function']=='category_frequencies' for c in r.calls))")
    assert line == "1"
