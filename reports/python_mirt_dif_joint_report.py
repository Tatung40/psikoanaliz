"""Joint DIF public projection; internal development records stay unchanged."""
import io
import json
import zipfile
from pathlib import Path
from reports.irt_b14_report import safe_frame


def _markdown_table(frame):
    """Render the same safe public projection used by CSV/XLSX."""
    clean = safe_frame(frame)
    def cell(value):
        if value is None:
            return ''
        try:
            if value != value:
                return ''
        except (TypeError, ValueError):
            pass
        return str(value).replace('\\', '\\\\').replace('|', '\\|').replace('\n', ' ')
    headers = [cell(name) for name in clean.columns]
    rows = ['| ' + ' | '.join(headers) + ' |',
            '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    rows.extend('| ' + ' | '.join(cell(value) for value in row) + ' |'
                for row in clean.itertuples(index=False, name=None))
    return '\n'.join(rows)


def public_result(result):
    """Copy ordinary analysis fields, never promote archived descriptive p fields."""
    raw = result['tables']['DIF']
    columns = ['Contrast','Groups','Family','Item','LR','df']
    dif = raw[[c for c in columns if c in raw]].copy()
    for name in ('p','Holm'):
        dif[name] = raw[name].copy() if name in raw else float('nan')
    meta = {k:v for k,v in result['metadata'].items() if k in (
        'Model','Items','Anchors','Studied','Groups',
        'Group_order',
        'Original_levels','N','Excluded_other_groups','Families','Category_labels','Identification','Holm','Pairwise_metric',
        'Missing','Latent_identification')}
    meta.update(Guide='docs/JOINT_DIF_POINTWISE_GUIDE.md')
    tables = dict(DIF=dif)
    for name in ('Categories',):
        if name in result['tables']:
            tables[name] = result['tables'][name].drop(columns=[
                'Status','Decision','R_equivalence','Reason','p_uncertified','Holm_uncertified'],errors='ignore').copy()
    return dict(metadata=meta,tables=tables)


def downloads(result):
    result = public_result(result)
    metadata = result['metadata']
    tables = {name: frame.copy() for name, frame in result['tables'].items()}
    csv = safe_frame(tables['DIF']).to_csv(index=False).encode('utf-8-sig')
    settings = json.dumps(metadata, ensure_ascii=False, indent=2, default=str)
    guide = (Path(__file__).resolve().parents[1]/metadata['Guide']).read_text(encoding='utf-8')
    report = ('# Ortak çok gruplu DIF\n\n## Sayısal sonuçlar\n\n' +
              _markdown_table(tables['DIF']) + '\n\n## Yöntem ve açıklamalar\n\n' +
              guide + '\n\n```json\n' + settings + '\n```\n')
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
