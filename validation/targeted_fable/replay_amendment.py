"""Exact intermediate source view for the frozen D4 production manifest."""
OLD="    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter'}):".encode()
NEW="    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter', 'core.frequency_qualified_intervals', 'core.equating_shared_uncertainty', 'core.equating_ctt', 'ui.equating_view'}):".encode()
NOTICE_NEW="        # Licence, attribution and citation notices conveyed with the project sources (no licence is inferred).\n        for notice in ['LICENSE', 'COPYRIGHT_NOTICE.md', 'THIRD_PARTY_LICENSES.md', 'REFERENCES.md', 'CITATION.cff',\n                       *sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'licenses' / 'upstream').glob('*'))]:\n            if (ROOT / notice).is_file() and notice not in present:\n                archive.write(ROOT / notice, notice)\n                present.add(notice)\n        archive.writestr('README.txt', 'Licence, copyright and citation notices: see COPYRIGHT_NOTICE.md and THIRD_PARTY_LICENSES.md.\\n'\n                         'Exact prepared inputs are embedded in analysis.py and analysis-input.json.\\n'\n".encode()
NOTICE_OLD="        archive.writestr('README.txt', 'Exact prepared inputs are embedded in analysis.py and analysis-input.json.\\n'\n".encode()
def restore(data):
    # Documented licence-notice amendment (validation/SOURCE_AMENDMENTS.json, PR #299): exact reversal.
    if data.count(NOTICE_NEW)==1:
        data=data.replace(NOTICE_NEW,NOTICE_OLD)
    if data.count(NEW)!=1:
        raise ValueError("Replay amendment anchor missing or ambiguous")
    return data.replace(NEW,OLD)
