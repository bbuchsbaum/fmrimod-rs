"""Verify receipts, source provenance, selection and all pointwise decisions.

Run python evidence/ordinary-inference/audit.py from a full Git checkout.
--record is used only to bind a freshly completed study to a new ledger.
"""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import binomtest

from designs import CELLS,design
from diagnose import digest
from runner import ROOT,REPO

DATA=ROOT/'results'
LEDGER=DATA/'ledger.json'
REG=REPO/'crates/fmri-reg'
ISSUE='bd-01M9NFK6N60ZPHG6W9TYN5DD8A'
CANDIDATE='4d61f119811b63f3d570cb3deb3b4bd564bd59bf'
SECOND='ed055f87509de56f37a1914ffe26908b0c18a5df'
STUDY='942c09d4ef613adcfb42f349a52fcb32bf37b677'
RUN='cargo build --release --locked -p fmri-reg --all-features --example '
PREFIX='python evidence/ordinary-inference/'


def load(label):
    return json.loads((DATA/(label+'.json')).read_text())


def historical(revision,name):
    contents=subprocess.check_output(['git','show',revision+':'+name],cwd=REPO)
    return sha256(contents).hexdigest()


def audit_hashes():
    for ref,script in [('diagnosis','diagnose'),('spatial','spatial_screen'),
                       ('small_sample','small_sample'),('lag','lag_screen'),
                       ('pivots','pivots'),('broader','broader'),('library','library'),
                       ('sources','stage'),('assignment','assignment')]:
        assert load(ref)['script']==digest(ROOT/(script+'.py')),ref
    prev=ROOT.parent/'afni-reml'
    assert load('diagnosis')['design']==digest(prev/'calibrated/study.py')
    assert load('diagnosis')['reference']==digest(prev/'reference.py')
    assert load('spatial')['design']==digest(ROOT/'diagnose.py')
    assert load('broader')['pivots']==digest(ROOT/'pivots.py')
    assert load('library')['broader']==digest(ROOT/'broader.py')
    perf=load('performance')
    for key,path in [('generator',prev/'benchmark.py'),('primary',prev/'receipts/primary-8.json'),
                     ('script',ROOT/'cost.py'),('runner',ROOT/'runner.py')]:
        assert digest(path)==perf['hashes'][key]
    for file,expected in json.loads((prev/'receipts/primary-8.json').read_text())['source_hashes'].items():
        assert perf['source'][file]==expected
    assert len(perf['trials'])==3 and len({p['matched_hash'] for p in perf['trials']})==1
    assert all(p['matched_columns']==50000 and p['dense_max_error']<=2e-8 for p in perf['trials'])
    verify=load('verify')
    assert verify['candidate']==CANDIDATE and load('randomization')['candidate']==SECOND
    for file,revision in [('verify',CANDIDATE),('randomization',SECOND)]:
        for path,expected in load(file)['hashes'].items():
            if path.startswith('crates/') or path=='Cargo.lock':
                assert historical(revision,path)==expected,path
            if file=='verify' and path=='crates/fmri-reg/src/output.rs':
                # A later, independent entry point was exported alongside it.
                assert sha256((REPO/path).read_bytes().replace(b'pub mod randomization;\n',b'')).hexdigest()==expected
            else: assert digest(REPO/path)==expected,path
    confirm=load('confirmation')['sources']
    assert confirm['candidate']==CANDIDATE
    for hashes in [confirm['hashes'],load('external')['hashes'],load('finite')['sources']]:
        for name,expected in hashes.items():
            if name=='binary': assert verify['binary']==expected
            else: assert digest(ROOT/name)==expected,name
    assert confirm['binary']==perf['hashes']['binary']==verify['binary']
    for name in ['confirm.py','designs.py','results/matrix.json','CONFIRMATION.md']:
        assert historical(STUDY,'evidence/ordinary-inference/'+name)==digest(ROOT/name)
    for s in verify['r']:
        assert {r['backend'] for r in s['records']}=={'portable','accelerate'}
        assert all(e<2e-5 for r in s['records'] for e in r['errors'].values())
    assert max(verify['full']['projected_differences'])<1e-4
    assert min(verify['full']['mutations'])>1e-5
    assert all(abs(x['standardized'])<5 for x in verify['directions'])


def ratio(record):
    hits,n=record['count'],record['n']
    assert 0<=hits<=n and abs(record['rate']-hits/n)<1e-12
    bounds=binomtest(hits,n).proportion_ci(method='wilson')
    np.testing.assert_allclose(record['wilson'],bounds,rtol=1e-11,atol=1e-12)
    return bounds


def metric(v,n):
    assert v['failure']['n']==n
    fail=ratio(v['failure']).high
    m=n-v['failure']['count']
    if not m:
        assert not v['passes']
        return False
    assert v['coverage']['n']==m
    lo,hi=ratio(v['coverage'])
    assert v['coverage']['count']+v['rejection'][0]['count']==m
    assert abs(v['joint']-v['coverage']['count']/n)<1e-12
    assert abs(v['se_ratio']-v['mean_se']/v['sd'])<1e-12
    for p in v['rejection']+[v['observed_zero_rejection']]+list(v.get('power',{}).values()):
        assert p['n']==m
        ratio(p)
    assert all(a['count']>=b['count'] for a,b in zip(v['rejection'],v['rejection'][1:]))
    rule=lo>=.93 and hi<=.97 and fail<=.01
    assert v['cover_delivery']==rule
    assert v['passes']==(rule and .95<=v['se_ratio']<=1.05)
    return v['passes']


def audit_studies():
    cells=load('confirmation')['cells']
    matrix=load('matrix')
    assert len(cells)==len(CELLS)==len(matrix)==43
    assert len(set(x['target_sha256'] for x in cells))==43
    seeds=set()
    for i,(item,c,design_spec) in enumerate(zip(cells,CELLS,matrix)):
        assert item['index']==i and item['cell']==json.loads(json.dumps(asdict(c)))==design_spec['cell']
        x,contrast,spec,_=design(c,i)
        assert item['design_sha256']==sha256(x.astype('<f8').tobytes()).hexdigest()
        assert item['df']==len(x)-len(contrast)==len(spec['rows'])-np.linalg.matrix_rank(x)
        assert len(item['banks'])==(1 if c.arm=='stress' else 3)
        assert len(item['selections'])==106
        assert sum(item['selections'])+sum(item['failures'].values())==c.n
        metric(item['conditional'],c.n)
        if 'runwise' in item and 'unavailable' not in item['runwise']: metric(item['runwise'],c.n)
        passed=[metric(item['known'],c.n)]
        if c.err=='gaussian': assert passed[0]
        for j,b in enumerate(item['banks']):
            seed=tuple(b['seed'])
            assert seed==(3602113,i,j) and seed not in seeds
            seeds.add(seed)
            assert b['receipt']['binary_sha256']==load('verify')['binary']
            passed.append(metric(b['results'],c.n))
        assert item['all_pass']==all(passed)
        if c.arm=='tail':
            for j,bounds in enumerate([(.008,.012),(.0007,.0013)],1):
                stats=[item['known']]+[b['results'] for b in item['banks']]
                assert item['tails_pass'][j-1]==all(
                    v['rejection'][j]['wilson'][0]>=bounds[0] and
                    v['rejection'][j]['wilson'][1]<=bounds[1] for v in stats)
    assert sum(x['cell']['n'] for x in cells)==1400000
    s=load('sources')
    assert len(s['rest'])==len(set(s['rest']))==24 and len(s['records'])==27
    public=load('external')
    random=load('randomization')
    assert len(public['rest'])==len(random['rest'])==24 and len(public['bart'])==3
    assignments=load('assignment')
    assert assignments['rank_decisions']==26240 and assignments['assignments']==128
    assert assignments['all_ties_unbounded'] and assignments['coverage']==[122/128]*5
    assert random['synthetic']['decisions']==520
    for sample in [random['synthetic'],*random['rest']]:
        assert {r['backend'] for r in sample['checks']}=={'portable','accelerate'}
        assert max(r['max_error'] for r in sample['checks'])<2.e-8
    assert sum(sample['attempts'] for sample in random['rest'])==6144
    for i,(tasks,draws) in enumerate(zip(public['rest'],random['rest'])):
        assert {r['task'] for r in tasks}=={'block','slow','randomized'}
        for t in tasks:
            assert t['index']==i and t['receipt']['binary_sha256']==load('verify')['binary']
            assert t['increment_error']<2.e-8 and t['width_error']<2.e-8
            if t['task']=='randomized':
                assert draws['rejections']==round(t['methods']['assignment']['rejection']*draws['attempts'])
            for name,measures in t['methods'].items():
                if name!='local': assert measures['available']==measures['attempts']==256
    from external import aggregate
    assert aggregate(public['rest'])==public['aggregate']
    assert all(x['paired']==256 for x in public['bart'])
    out=load('finite')
    assert len(out['laws'])==19
    assert sum(len(study['inputs']) for study in out['studies'])==18
    for study in out['studies']:
        assert study['sphere_error']<1e-7
        for v in study['inputs']:
            ratio(v['coverage'])
            ratio(v['power'])
            assert v['listed']==(v['label'] in out['laws'])
            assert v['mean_width']>0 and v['independent_datasets']==20000


def ledger():
    verify=load('verify')
    random=load('randomization')
    tracked=sorted(p for p in [*ROOT.glob('*.py'),*ROOT.glob('*.R'),*DATA.glob('*.json'),
             ROOT/'PLAN.md',ROOT/'CONFIRMATION.md',ROOT/'SUPPLEMENT.md',ROOT/'METHODS.md'] if p!=LEDGER)
    return dict(issue=ISSUE,protocol=STUDY,platform=load('performance')['platform'],
        rust='1.91.1',python='3.12.11',numpy=verify['numpy'],scipy=verify['scipy'],
        nibabel=load('sources')['nibabel'],R=verify['r'][0]['provider'],
        threads=dict(OPENBLAS_NUM_THREADS=1,VECLIB_MAXIMUM_THREADS=1,OMP_NUM_THREADS=1),
        hashes={str(p.relative_to(ROOT)):digest(p) for p in tracked},capabilities=[
        dict(entry='fmri_reg::output::ordinary::{DirectionalDesign,PreparedDirectional,arma_grid}',
            revision=CANDIDATE,scope='One pointwise fixed-design GLS contrast on a finite ARMA grid',
            oracle='Partial peer. ARMAacf, QR and independent L-BFGS-B in R. Independent dense Python, analytic Student and direct simulation conditional on residual direction for novel calibration.',
            binary_sha256=verify['binary'],tolerances=verify['tolerance'],sources=verify['hashes'],
            commands=[RUN+'ordinary',PREFIX+'verify.py "$D/verify.json"',PREFIX+'confirm.py "$D/confirm"',
                      PREFIX+'external.py "$D/public" "$D/ext"'],
            artifacts=['results/verify.json','results/confirmation.json','results/external.json','results/performance.json']),
        dict(entry='fmri_reg::output::randomization::RandomizedContrast',revision=SECOND,
            scope='Sharp additive coefficient under a known assignment mechanism, fixed nuisance projection',
            oracle='Partial peer. Direct R QR ranks, exhaustive finite assignment tests and independent Python inversion.',
            binary_sha256=random['binary'],tolerances=dict(rank='exact',endpoints_atol=2e-8,endpoints_rtol=2e-8),
            sources=random['hashes'],commands=[RUN+'randomized_labels',
                PREFIX+'check_randomization.py "$D/public" "$D/randomization.json"'],
            artifacts=['results/assignment.json','results/randomization.json'])])


if __name__=='__main__':
    assert __debug__, 'audit requires Python assertions'
    audit_hashes()
    audit_studies()
    if sys.argv[1:]==['--record']: LEDGER.write_text(json.dumps(ledger(),indent=2,allow_nan=False)+'\n')
    assert json.loads(LEDGER.read_text())==ledger()
    print('Verified both compiled paths, all 43 cells, public clusters, supplemental cases and paired timings.')
