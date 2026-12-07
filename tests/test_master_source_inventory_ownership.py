"""Source-inventory lexical ownership; no scientific computation or certification."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from validation.global_output_closure import master_inventory as module

class SourceInventoryOwnership(unittest.TestCase):
 def test_nested_declarations_belong_to_innermost_function(self):
  source="""outside={"root_marker":1}
def outer():
 tables={"tables":{},"outer_marker":1}
 def inner():
  state={"tables":{},"inner_marker":1}
  state["coefficients"]=3
  return {"estimate_marker":2}
 return inner()
"""
  with tempfile.TemporaryDirectory()as name:
   root=Path(name);(root/"example.py").write_text(source)
   folder=root/"validation/mega_scientific_closure_iii";folder.mkdir(parents=True)
   (folder/"INVENTORY.json").write_text(json.dumps(dict(total_cells=699,counts_after={})))
   with patch.object(module,"ROOT",root):result=module.inventory()
  records=result["source_candidates"];ids={r["id"]for r in records}
  self.assertIn("example.py|inner|estimate_marker",ids)
  self.assertIn("example.py|inner|coefficients",ids)
  self.assertIn("example.py|inner|inner_marker",ids)
  self.assertIn("example.py|outer|outer_marker",ids)
  self.assertIn("example.py|<module>|root_marker",ids)
  self.assertNotIn("example.py|outer|inner_marker",ids)
  self.assertNotIn("example.py|outer|estimate_marker",ids)
  self.assertNotIn("example.py|outer|coefficients",ids)
  self.assertEqual(len(ids),len(records))
  self.assertFalse(result["platform_exhaustive"])
  self.assertFalse(result["semantic_scope_review_complete"])
  self.assertTrue(all(r["numerical_status"]=="UNREVIEWED"for r in records))
 def test_disjoint_and_module_lines(self):
  import ast
  nodes=[n for n in ast.walk(ast.parse("x=1\ndef first():\n return 1\ndef second():\n return 2\n"))if isinstance(n,ast.FunctionDef)]
  self.assertIsNone(module._enclosing_function(nodes,1))
  self.assertEqual(module._enclosing_function(nodes,3).name,"first")
  self.assertEqual(module._enclosing_function(nodes,5).name,"second")
if __name__=="__main__":unittest.main()
