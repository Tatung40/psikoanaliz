"""Exact intermediate source view for the frozen D4 production manifest."""
OLD="    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter'}):".encode()
NEW="    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter', 'core.frequency_qualified_intervals', 'core.equating_shared_uncertainty', 'core.equating_ctt', 'ui.equating_view'}):".encode()
def restore(data):
    if data.count(NEW)!=1:
        raise ValueError("Replay amendment anchor missing or ambiguous")
    return data.replace(NEW,OLD)
