"""Regression checks for the post-registration validation gates only."""
import json
import tempfile
import unittest
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from validation.polytomous_local_fit import sx2_conditional_validation as gate

ARCHIVE = Path(__file__).resolve().parents[1] / "validation/polytomous_local_fit/sx2_conditional_confirmation"


class TestConditionalValidation(unittest.TestCase):
    def test_archived_full_chain_mcse(self):
        self.assertEqual(gate.mcse_failures(ARCHIVE), [])

    def test_mcse_boundary_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            records = [{"design": [m], "0.05": {"se": .004}} for m in ("PCM", "RSM")]
            for stage in ("F3", "F4"):
                (folder / f"{stage}.json").write_text(json.dumps(records))
            self.assertEqual(gate.mcse_failures(folder), [])
            for bad in (.004000001, float("nan"), float("inf"), -.001, None):
                records[0]["0.05"]["se"] = bad
                (folder / "F4.json").write_text(json.dumps(records))
                self.assertTrue(any("F4" in msg for msg in gate.mcse_failures(folder)))
            (folder / "F4.json").unlink()
            self.assertTrue(gate.mcse_failures(folder))

    def test_practical_limits_before_rounding(self):
        times = {"PCM": [15., 30., 16.], "RSM": [18., 21., 20.]}
        sds = [.012] * 49
        self.assertEqual(gate.practical_failures(times, sds), [])
        for model in times:
            for bad in (30.000001, float("nan"), float("inf"), -1.):
                modified = {**times, model: [15., 16., bad]}
                self.assertTrue(gate.practical_failures(modified, sds))
        for bad in (.012000001, float("nan"), float("inf"), -.01):
            self.assertTrue(gate.practical_failures(times, sds[:-1] + [bad]))
        self.assertTrue(gate.practical_failures(times, sds[:-1]))

    def test_cli_propagates_failures(self):
        for mode in ("check", "practical"):
            with patch.object(gate, mode, return_value=1):
                self.assertEqual(gate.main([mode, "unused"]), 1)
            with patch.object(gate, mode, return_value=0):
                self.assertEqual(gate.main([mode, "unused"]), 0)

    def test_practical_runner_returns_failure_and_retains_output(self):
        # Fast stand-in for the frozen expensive calls. This exercises the real
        # orchestration, SD evaluation, exit status and archive write.
        import gzip
        import numpy as np

        sizes = (4, 5, 4, 3, 6, 8, 12)
        designs = {str(i): ("PCM", j) for i, j in enumerate(sizes)}
        frozen = SimpleNamespace(
            CASES=designs, NEW={}, length=lambda _: 10000, STEPS=2,
            data=lambda *args: args, test=lambda *args: None, one=lambda task: None,
        )

        class FakePool:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def map(self, fn, tasks, chunksize):
                return [np.full(task[0][1] + 1, .5) for task in tasks]

        for elapsed, expected in ((30., 0), (30.000001, 1)):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "new.csv.gz"
                # The first PCM timing may fail; RSM still passes.
                clock = [0., elapsed, 100., 101., 200., 201.,
                         300., 301., 400., 401., 500., 501.]
                with patch.dict(sys.modules, {"sx2_conditional_practical": frozen}), \
                     patch.object(gate, "Pool", FakePool), \
                     patch.object(gate.time, "perf_counter", side_effect=clock):
                    self.assertEqual(gate.main(["practical", str(output)]), expected)
                    self.assertEqual(len(gzip.decompress(output.read_bytes()).splitlines()), 2100)
                    original = output.read_bytes()
                    with self.assertRaises(FileExistsError):
                        gate.practical(output)
                    self.assertEqual(output.read_bytes(), original)
