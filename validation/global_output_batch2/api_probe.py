"""No-fit executable API discovery; source evidence only."""
import inspect,json,importlib.metadata
from pathlib import Path
import mirt
from tests.binary_methods_frozen import archived
from mirt.models import RatingScaleModel
_,out=archived("2PL")
print("B2_API="+json.dumps({"mirt":importlib.metadata.version("mirt"),"fscores":str(inspect.signature(mirt.fscores)),"FitResult":str(inspect.signature(type(out.fit))),"RatingScaleModel":str(inspect.signature(RatingScaleModel)),"RSM_set_parameters":str(inspect.signature(RatingScaleModel.set_parameters)),"no_item_calibrations":True}))
print("B2_FSCORES_SOURCE_BEGIN");print(inspect.getsource(mirt.fscores));print("B2_FSCORES_SOURCE_END")
base=Path(mirt.__file__).parent
for p in base.rglob("*.py"):
 if "scoring" in str(p) and ("wle" in p.name or "map" in p.name or "sum" in p.name):
  print("B2_SCORER_SOURCE="+str(p.relative_to(base)));print(p.read_text()[:24000])
