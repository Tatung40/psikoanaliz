"""One retained lme4 fit per new design; two independent glmmTMB references."""
import io,json,os,subprocess,time,traceback
from pathlib import Path
import numpy as np
from core import generalizability_advanced as ga
from core.reproducible import Recorder,bundle,python_code
from tests.test_gtheory_designs import CASES,fixture
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'validation-output/gtheory-designs';OUT.mkdir(parents=True,exist_ok=True)
report=dict(base="8d12ff5271dcd248951933308128af29fb05dc7d",head=os.getenv("GITHUB_SHA"),
 cases={},original699_status_changes=0,new_estimation_engines=0,multivariate_engine_changed=False,simulations=0)
def save():
 (OUT/'REPORT.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()if isinstance(x,np.generic)else str(x))+'\n')
for name,spec in CASES.items():
 started=time.process_time();case=OUT/name;case.mkdir(exist_ok=True)
 entry=dict(passed=False,glmmTMB=name in ('nested_i_cross_r','mixed'),gtheory=name=='crossed')
 report['cases'][name]=entry
 try:
  data=fixture(spec,name=='partial');columns={f:f for f in spec['facets']}
  prepared,counts,check=ga.structure(data,spec,columns,'score')
  rec=Recorder('Structured G design')
  if name=='mixed':
   # One actual library fit through the canonical UI, reused for R comparisons.
   from streamlit.testing.v1 import AppTest
   page='Genellenebilirlik Kuramı (G ve D Çalışmaları)'
   app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=240)
   for k,v in dict(raw_df=data,nav_page=page,gt_design='Yapılandırılmış desen',
                  gt_structured_fixed=['i'],_presentation_locale='tr').items():app.session_state[k]=v
   app.run();assert not app.exception and not app.error
   app.button(key='gt_structured_run').click().run()
   assert not app.exception and not app.error
   result=app.session_state['gt_structured_result']
   assert not any(x.key=='gt_engine'for x in app.selectbox)
   before=result
   for locale in ('en','tr'):
    app.radio(key='_presentation_locale_control').set_value(locale).run()
    assert app.session_state['_presentation_locale']==locale
    from ui.i18n import t
    assert any(e.label==t('gtdesign.title',locale)for e in app.expander)
    assert not app.exception and not app.error and app.session_state['gt_structured_result']is before
   rec=app.session_state['_repro_pages'][page]
   assert not rec.errors
   from docx import Document
   academic=Document(io.BytesIO(app.session_state['_academic_history'][page]['docx']))
   assert academic.tables
   entry['actual_TR_EN_UI_and_Word']=True
  else:
   result=rec.invoke(ga.analyze,(data,spec,columns,'score'),{'engine':'REML'})
  entry.update(status=result['status'],coefficients_available=not result['d'].empty,
               kernel_condition=check['kernel_condition'],formula=result['settings']['convergence']['formula'])
  assert result['settings']['convergence']['fixed_rank']==check['fixed_rank']
  prepared.to_csv(case/'data.csv',index=False)
  result['variance'][['Variance']].to_csv(case/'variance.csv',index_label='source')
  coeff={**result['g'].iloc[0].to_dict(),**(result['errors'].iloc[0].to_dict()if not result['errors'].empty else {})}
  # RFC-compliant JSON: a scientifically withheld estimate is null, never NaN.
  coeff={k:float(v) if np.isfinite(v) else None for k,v in coeff.items()}
  config=dict(plan=check['plan'],counts=counts,logLik=result['settings']['convergence']['logLik'],
              coefficients=coeff,glmmTMB=entry['glmmTMB'],gtheory=entry['gtheory'])
  (case/'case.json').write_text(json.dumps(config,indent=2,allow_nan=False))
  # Archive all actual diagnostics before independent comparisons.
  (case/'PYTHON_RAW.json').write_text(json.dumps(dict(settings=result['settings'],coefficients=coeff),indent=2))
  from ui.generalizability_view import exports
  tables,files,academic=exports(result,.8,ga.design_tables(result,.8))
  assert result['method']in academic and 'EXPERIMENTAL'in result['settings']['qualified_scope']
  import pandas as pd
  back=pd.read_excel(io.BytesIO(files['G_D.xlsx']),sheet_name='variance',index_col=0)
  np.testing.assert_allclose(back.Variance,result['variance'].Variance,rtol=1e-10,atol=1e-10)
  for k,v in files.items():
   if k in ('G_D.xlsx','RAPOR.txt','settings.json'): (case/k).write_bytes(v)
  manifest=rec.manifest();assert not manifest['unsupported']
  code=python_code(manifest);assert code is not None
  import zipfile
  if name=='mixed':
   replay=case/'replay';replay.mkdir(exist_ok=True)
   with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as archive:archive.extractall(replay)
   indices=[i for i,c in enumerate(manifest['calls'])if c['module']=='core.generalizability_advanced'and c['function']=='analyze']
   assert len(indices)==1
   (replay/'analysis.py').write_text(code+'\nimport json\njson.dump(results['+str(indices[0])+']["variance"].Variance.tolist(),open("replayed.json","w"))\n')
   done=subprocess.run([os.sys.executable,'analysis.py'],cwd=replay,capture_output=True,text=True,timeout=60)
   assert done.returncode==0,done.stderr[-2000:]
   np.testing.assert_allclose(json.loads((replay/'replayed.json').read_text()),result['variance'].Variance,rtol=1e-8,atol=1e-8)
   entry['fresh_replay']=True
  raw=case/'R_RAW.json'
  raw.unlink(missing_ok=True)  # never mistake stale evidence for this invocation
  done=subprocess.run(['Rscript',str(ROOT/'validation/gtheory_designs/reference.R'),str(case)],capture_output=True,text=True,timeout=120)
  (case/'R.log').write_text(done.stdout+'\n'+done.stderr)
  if raw.is_file():entry['R']=json.loads(raw.read_text())
  assert done.returncode==0,(done.stderr or done.stdout or repr(entry.get('R')))[-1500:]
  assert raw.is_file(),'R reference exited without R_RAW.json'
  assert result['status']=='LIBRARY TESTED' and entry['coefficients_available'],'No admitted G/D for this fixture'
  entry['passed']=True
 except Exception:entry['error']=traceback.format_exc()
 entry['parent_CPU_seconds']=time.process_time()-started
 save()
print('GTHEORY_DESIGNS='+json.dumps(report),flush=True)
raise SystemExit(0 if all(x['passed']for x in report['cases'].values())else 1)
