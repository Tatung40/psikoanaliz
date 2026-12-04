"""Offline convergence-code decoding only; missing codes never become convergence."""
import math
def parse_codes(values):
 if not isinstance(values,(list,tuple)):
  raise TypeError("R convergence codes must be an explicit per-row sequence")
 result=[]
 for value in values:
  if value is None or isinstance(value,bool):
   result.append(None);continue
  try:n=float(value)
  except (ValueError,TypeError):result.append(None);continue
  result.append(n if math.isfinite(n)else None)
 return result
def summarize_codes(values):
 parsed=parse_codes(values);counts={}
 for n in parsed:
  key="UNAVAILABLE"if n is None else str(int(n))if n.is_integer()else str(n)
  counts[key]=counts.get(key,0)+1
 return dict(rows=len(parsed),code_counts=counts,accepted_code_count=sum(n in(1.,2.)for n in parsed),
  refused_or_unknown_count=sum(n not in(1.,2.)for n in parsed),all_codes_accepted=bool(parsed)and all(n in(1.,2.)for n in parsed))
