"""Human-readable item-fit tables only; raw statistics and inference gates are untouched."""
import pandas as pd

NOTE = "—: p değeri uygulanamıyor veya sunulmuyor; bu hücrelerden madde uyumu kararı verilmez."

def itemfit_frame(frame):
    """Copy a recognized item-fit table, hiding empty p columns without inventing decisions."""
    if not isinstance(frame, pd.DataFrame):
        return frame
    names = {str(c).casefold().replace("_", "").replace("-", "").replace(" ", "") for c in frame}
    if not names.intersection({"sx²", "sx2", "infit", "outfit", "infitmnsq", "outfitmnsq"}):
        return frame
    out = frame.copy()
    def missing(value):
        if isinstance(value, str):
            return value.strip().casefold() in {"", "nan", "none", "na", "n/a", "<na>", "—", "-"}
        return bool(pd.isna(value))
    changed = False
    for column in list(out):
        name = str(column).casefold().strip()
        if not (name in {"p", "q", "p_value", "p_value_adjusted", "p.adjust", "p_adj", "p_fdr", "p_holm", "p (bh-fdr)", "fdr", "bh-fdr"}
                or name.startswith(("p.s_", "p_s_", "p.s-", "p_s-"))
                or name.endswith((" referans p", "referans q"))):
            continue
        absent = out[column].map(missing)
        if absent.any() or len(out) == 0:
            changed = True
            if absent.all():
                out = out.drop(columns=[column])
            else:
                out[column] = out[column].astype(object).where(~absent, "—")
    if changed:
        out.attrs["itemfit_presentation_note"] = NOTE
    return out

def format_itemfit_docx(doc):
    """Apply the same rule to existing Word tables, preserving other columns and failure text."""
    notes = set()
    for table in doc.tables:
        if not table.rows:
            continue
        headers = [cell.text for cell in table.rows[0].cells]
        if len(set(headers)) != len(headers):
            continue
        frame = pd.DataFrame([[cell.text for cell in row.cells] for row in table.rows[1:]], columns=headers)
        shown = itemfit_frame(frame)
        note = shown.attrs.get("itemfit_presentation_note")
        if not note:
            continue
        notes.add(note)
        for index in reversed(range(len(headers))):
            if headers[index] not in shown:
                for row in table.rows:
                    row._tr.remove(row.cells[index]._tc)
                table._tbl.tblGrid.remove(table._tbl.tblGrid.gridCol_lst[index])
        for row, values in zip(table.rows[1:], shown.itertuples(index=False, name=None)):
            for cell, value in zip(row.cells, values):
                if cell.text != str(value):
                    cell.text = str(value)
    for note in sorted(notes):
        if not any(p.text == note for p in doc.paragraphs):
            doc.add_paragraph(note)
