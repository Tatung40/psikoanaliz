"""Localize presentation files only. Reproducibility bundles stay canonical."""
import io
import zipfile

from ui.i18n import export_bytes


def localized(archive,locale,scope=None):
    if locale=="en":
        # Filter the canonical presentation fields before translation,
        # in the same order as standalone CSV, Excel and Word.
        from ui.presentation import clean_export
        archive=clean_export(archive,"application/zip")
    buf=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive)) as source, zipfile.ZipFile(
            buf,"w",zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            raw=source.read(name)
            if name.lower().endswith(".csv") and not raw.startswith(b"\xef\xbb\xbf"):
                raw=b"\xef\xbb\xbf"+raw
            if name=="KAPSAM.txt" and scope is not None:
                raw=scope.encode("utf8")
            target.writestr(name,export_bytes(raw,name,locale=locale))
    return buf.getvalue()


def scope(locale,code):
    from ui.i18n import t
    return t("ui.polyrecovery.scope_p4" if code=="P4" else "ui.polyrecovery.scope",locale)
