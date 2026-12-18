"""Joint DIF exports retain the numerical-only disclosure and full provenance."""
import io
import json
import zipfile
from reports.irt_b14_report import safe_frame


def downloads(result):
    metadata = result['metadata']
    tables = {name: frame.copy() for name, frame in result['tables'].items()}
    for key in ('Status', 'Inference', 'R_evidence_scope', 'Data_SHA256', 'Limitations'):
        tables['DIF'][key] = metadata[key]
    csv = safe_frame(tables['DIF']).to_csv(index=False).encode('utf-8-sig')
    settings = json.dumps(metadata, ensure_ascii=False, indent=2, default=str)
    report = ('# Joint multigroup DIF — NOT CERTIFIED\n\n'
              'Numerical validation only. Decisions and inference remain WITHHELD.\n\n'
              + metadata['Limitations'] + '\n\n```json\n' + settings + '\n```\n')
    workbook = io.BytesIO()
    import pandas as pd
    with pd.ExcelWriter(workbook, engine='xlsxwriter', engine_kwargs={'options': {'strings_to_formulas': False, 'strings_to_urls': False}}) as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        pd.DataFrame([{'Field': key, 'Value': json.dumps(value, ensure_ascii=False, default=str)} for key, value in metadata.items()]).to_excel(writer, sheet_name='Metadata', index=False)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('settings.json', settings)
        z.writestr('report.md', report)
        z.writestr('results.xlsx', workbook.getvalue())
        for name, frame in tables.items():
            z.writestr(name+'.csv', safe_frame(frame).to_csv(index=False).encode('utf-8-sig'))
    return dict(csv=csv, xlsx=workbook.getvalue(), report=report.encode(), zip=archive.getvalue())
