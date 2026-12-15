import io, zipfile
from pathlib import Path
from core import reproducible

ROOT = Path(__file__).resolve().parents[1]


def test_offline_zip_carries_exact_notice_files():
    z = zipfile.ZipFile(io.BytesIO(reproducible.bundle({'packages': {}, 'calls': []}, '')))
    names = set(z.namelist())
    required = ['COPYRIGHT_NOTICE.md', 'THIRD_PARTY_LICENSES.md', 'REFERENCES.md', 'CITATION.cff',
                *[str(p.relative_to(ROOT)) for p in (ROOT / 'licenses' / 'upstream').glob('*')]]
    for name in required:
        assert name in names and z.read(name) == (ROOT / name).read_bytes(), name
    assert ('LICENSE' in names) == (ROOT / 'LICENSE').is_file()
    assert b'COPYRIGHT_NOTICE.md' in z.read('README.txt')
