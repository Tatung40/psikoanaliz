"""Lossless same-call numerical DAG keys; digests alone never authorize reuse."""
import struct
import numpy as np


def exact_key(value):
    if isinstance(value,np.ndarray):
        body=exact_key(value.tolist()) if value.dtype.hasobject else np.ascontiguousarray(value).tobytes()
        return ('array',value.dtype.str,repr(value.dtype.descr),value.shape,body)
    if isinstance(value,np.generic):return exact_key(np.asarray(value))
    if isinstance(value,dict):return ('dict',tuple(sorted(((exact_key(k),exact_key(v)) for k,v in value.items()),key=repr)))
    if isinstance(value,(tuple,list)):return (type(value).__name__,tuple(exact_key(v) for v in value))
    if type(value) is float:return ('float',struct.pack('>d',value))
    if value is None or type(value) in (str,bytes,bool,int):return (type(value).__name__,value)
    raise ValueError('Unsupported exact cache identity')


def point_key(p):
    """Full physical point, consumed typed data, equality/design and actual rules."""
    return exact_key(dict(model=p.model,scope=p.scope,names=p.names,keys=p.keys,
        x=p.x,latent=p.latent_sources,data=p.originals,patterns=p.patterns,counts=p.counts,
        maps=p.maps,free_slopes=p.free_slopes,free_intercepts=p.free_intercepts,
        bounds=p.bounds,n_quadpts=p.n_quadpts,
        native=p.quadrature_arrays(),common=p.quadrature_arrays(scheme='common')))


def detached(value):
    """Detach mutable result containers; numerical buffers are immutable bytes."""
    if isinstance(value,dict):return {k:detached(v) for k,v in value.items()}
    if isinstance(value,list):return [detached(v) for v in value]
    if isinstance(value,tuple):return tuple(detached(v) for v in value)
    if isinstance(value,np.ndarray) and value.flags.writeable:raise ValueError('Mutable cached numerical buffer')
    return value
