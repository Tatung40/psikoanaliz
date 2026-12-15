"""Exact new-to-parent source view, followed by the existing frozen GT amendment."""
import json
from pathlib import Path
def restore(name,raw):
 pairs=json.loads(Path(__file__).with_name("SOURCE_REVERSALS.json").read_text()).get(name,[])
 if not pairs:return raw
 text=raw.decode()
 if not any(p["new"] in text for p in pairs):return raw
 for pair in reversed(pairs):
  if text.count(pair["new"])!=1:raise ValueError("Missing/ambiguous design amendment")
  text=text.replace(pair["new"],pair["old"],1)
 return text.encode()
