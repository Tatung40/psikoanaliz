"""Public fields only; fake numerical receipts are not scientific evidence."""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from core import joint_dif_boundary as b
from reports.python_mirt_dif_joint_report import downloads, public_result
from tests.test_joint_boundary_pointwise import result_and_cache


def test_eligible_public_fields_and_internal_record_unchanged():
    r,c,d = result_and_cache()
    b.apply_boundary_inference(r,c,d)
    r['tables']['DIF']['Decision'] = 'WITHHELD'
    r['tables']['DIF']['p_uncertified'] = np.nan
    original = r['tables']['DIF'].copy(deep=True)
    p = public_result(r)
    assert {'LR','df','p','Holm','Method'} <= set(p['tables']['DIF'])
    assert p['tables']['DIF'].p.notna().all()
    assert p['metadata']['Data_SHA256'] == r['metadata']['Data_SHA256']
    assert not {'Decision','p_uncertified','Numerical_reason'} & set(p['tables']['DIF'])
    pd.testing.assert_frame_equal(original,r['tables']['DIF'])
    out = downloads(r)
    with zipfile.ZipFile(io.BytesIO(out['zip'])) as z:
        for name in ('report.md','settings.json','DIF.csv'):
            text = z.read(name).decode('utf-8-sig')
            assert not any(label in text for label in ('CERTIFIED','VALIDATED','WITHHELD'))
        assert json.loads(z.read('settings.json'))['Boundary_m'] == 24


def test_failed_diagnostics_do_not_expose_descriptive_p_as_inference():
    r,c,d = result_and_cache()
    r['tables']['DIF']['p_uncertified'] = .00001
    r['tables']['DIF']['Holm_uncertified'] = .00002
    p = public_result(r)
    assert p['tables']['DIF'].p.isna().all() and p['tables']['DIF'].Holm.isna().all()
    assert p['tables']['DIF'].Explanation.eq(b.UNAVAILABLE).all()


def test_joint_ui_projects_before_render_and_preserves_method_guide():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    source = (root/'ui/python_mirt_dif_view.py').read_text(encoding='utf-8')
    joint = source.split("JOINT_KEY=",1)[1]
    assert "result=public_result(saved['result'])" in joint
    assert not any(label in joint for label in ('CERTIFIED','VALIDATED','WITHHELD'))
    guide = (root/'docs/JOINT_DIF_POINTWISE_GUIDE.md').read_text(encoding='utf-8')
    assert 'M=2' in guide and 'M=6' in guide and 'sonlu örneklem' in guide.lower()


def test_boundary_presentation_preserves_both_languages():
    from ui.i18n import translate
    for text in (b.METHOD,b.UNAVAILABLE,b.LIMITATIONS):
        assert translate(text,'tr') == text
        english = translate(text,'en')
        assert english != text
        assert not any(label in english for label in ('CERTIFIED','VALIDATED','WITHHELD'))
