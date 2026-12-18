import json,unittest
from pathlib import Path
from validation.mnrm3d_louis.verify import verify,HERE
class TestFrozenLouisEvidence(unittest.TestCase):
    def test_raw_gates(self):
        self.assertTrue(verify()["passed"])
    def test_tampering_fails(self):
        with self.assertRaises(AssertionError):verify(raw=b"invalid")
    def test_historical_cells_unchanged(self):
        path=HERE.parent/"global_output_closure/MASTER_INVENTORY.json"
        inventory=json.loads(path.read_text())
        self.assertEqual(len(inventory["cells"]),699)
        cells={c["stable_cell_id"]:c for c in inventory["cells"]}
        scope=json.loads((HERE/"SCOPED_EVIDENCE.json").read_text())
        for rec in scope["targets"]:
            self.assertEqual(cells[rec["stable_cell_id"]]["cell_id"],rec["cell_id"])
            self.assertEqual(cells[rec["stable_cell_id"]]["after"],scope["historical_status"])
if __name__=="__main__":unittest.main()
