"""Verify the released study, source pins, referenced files and comparison counts offline."""
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
INDEX=R/'ledger.json'
PANELS=['simulations','focus','bands','joint','alignment','folded']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((R/(name+'.json')).read_text())


def inventory():
    files={p.relative_to(ROOT).as_posix():digest(p)
           for p in [*ROOT.glob('*'),*R.glob('*')] if p.is_file() and p!=INDEX
           and p.suffix in {'.py','.R','.md','.json','.csv','.svg'}}
    for key in ('pivots','spatial_screen','verify'):
        name=f'../ordinary-inference/{key}.py'
        files[name]=digest(ROOT/name)
    for f in R.glob('*.json'):
        if f==INDEX:
            continue
        data=json.loads(f.read_text())
        if isinstance(data,dict):
            for block in [data,data.get('versions',{}),data.get('screen',{}).get('versions',{})]:
                sources=block.get('sources',{})
                for path,h in sources.get('files',sources).items():
                    if digest(ROOT/path)!=h:
                        raise ValueError(f'{f.name} source changed at {path}')
                    files[path]=h
    return dict(sorted(files.items()))


def structure():
    links=0
    for doc in ROOT.glob('*.md'):
        for path in re.findall(r'\]\(([^)\s]+)\)',doc.read_text()):
            if path.startswith(('http://','https://')):
                continue
            name,_,anchor=path.partition('#')
            target=(doc.parent/name) if name else doc
            assert target.is_file() or target.resolve()==INDEX,(doc,path)
            if anchor and target.suffix=='.md':
                headings=re.findall(r'^#{1,6} (.*)$',target.read_text(),re.M)
                slugs={re.sub(r'[^\w -]','',h.lower()).replace(' ','-') for h in headings}
                assert anchor in slugs,(doc,path)
            links+=1
    for script in ROOT.glob('*.py'):
        ast.parse(script.read_text(),filename=script.name)
    for chart in ('summary','alias'):
        assert ElementTree.parse(R/(chart+'.svg')).getroot().tag.endswith('svg')
    assert read('runner')['script']==digest(ROOT/'test_runner.py')
    checks=read('checks')['dense']
    assert checks['anchors']==58 and checks['covariances']==21
    assert checks['max_final_risk']<=checks['ceiling']
    assert checks['estimate_radius_se_error']<2.e-9 and checks['root_error']<3.e-8
    hard=read('path_bound')
    assert hard['pairs'][2]['alternative']==0. and hard['pairs'][2]['null']==.25
    assert hard['pairs'][2]['upper_05']<hard['pairs'][2]['upper_07']<hard['required_power']
    target=read('refine')['power_target']
    a,b=read('refine_checks')['limits_with_R_control']
    assert b<target<a
    p=read('pulse_power')
    audited=read('pulse_checks')
    assert audited['input']==digest(R/'pulse_power.json') and audited['verified_rows']==6
    rows=p['designs']
    assert {k for k,v in rows.items() if v['results'][0]['excluded']}=={'transfer28'}
    assert not any(v['results'][1]['excluded'] for v in rows.values())
    assert audited['reference']['upper']<rows['transfer28']['target']
    assert read('balanced_check')['max_error']<1.e-10
    assert read('balanced_check')['delivered']==95 and read('balanced_check')['unavailable']==2
    assert read('audit_folded')['independent_refits']==960000
    assert len(read('audit_folded')['binding_checks'])==12
    for key,total in [('cardiac',35),('transfer30',35),('transfer28',17)]:
        block=read('folded')['panel'][key]['results']
        count=sum(all(block[j]['methods']['balanced'+str(k)]['accepted'] for k in [0,1])
                  for j in [*range(5,17),*range(22,45)])
        assert count==total
    assert read('sample')['script']==digest(ROOT/'fetch.py')
    assert read('staged')['script']==digest(ROOT/'stage.py')
    assert read('staged')['source']==digest(R/'sample.json')
    for key in ['example','balanced_example']:
        assert read(key)['input_sha256']==digest(ROOT/'scenarios.json')
    demo=read('balanced_example')
    assert demo['family']=='folded_balanced' and demo['seed']==4610103
    assert [v['methods']['candidate']['passes'] for v in demo['results'].values()]==[False,False,True]
    for key in ['example','refine']:
        assert read(key+'_checks')['input']==digest(R/(key+'.json'))
    assert read('example_checks')['script']==digest(ROOT/'test_design.py')
    assert read('example_checks')['loader']==digest(ROOT/'audit_tools.py')
    assert read('example_checks')['audit']==digest(ROOT/'audit.py')
    totals=dict(cells=0,independent_datasets=0,comparisons=0,failed_fits=0,known_failed=0)
    seen=set()
    seeds=set()
    comparisons={}
    for name in [*PANELS,'external']:
        report=read(name)
        audit=read('audit_'+name)
        assert audit['input']==digest(R/(name+'.json'))
        helper='audit_'+name if name in ('alignment','external','folded') else 'audit'
        assert audit['auditor']==digest(ROOT/(helper+'.py'))
        if name in ('alignment','folded'):
            assert audit['helpers']==digest(ROOT/'audit.py') and audit['loader']==digest(ROOT/'audit_tools.py')
        if name=='external':
            assert audit['participants']==32 and audit['rank_tests']==16384
            continue
        n=m=0
        for design,panel in report['panel'].items():
            results=panel['results']
            items=results.values() if isinstance(results,dict) else results
            for case in items:
                sha=case['input_sha256']
                seed=tuple(case['seed'])
                assert sha not in seen and seed not in seeds
                seen.add(sha)
                seeds.add(seed)
                n+=1
                assert case['methods']['known']['coverage_pass']
                for label,val in case['methods'].items():
                    assert val['success']==val['attempts']==40000
                    comparisons[name,design,sha,label]=val
                    m+=1
        assert dict(cells=n,independent_datasets=40000*n,comparisons=m,
                    failed_fits=0,known_failed=0)==audit['counts']
        for field,value in audit['counts'].items():
            totals[field]+=value
    with (R/'estimates.csv').open() as fh:
        for row in csv.DictReader(fh):
            key=tuple(row[k] for k in ('panel','design','input_sha256','method'))
            fit=comparisons.pop(key)
            assert float(row['coverage'])==fit['coverage']['rate']
            assert float(row['relative_width'])==fit['relative_width']['value']
            assert float(row['rejection_2.8'])==fit['power']['2.8']['rejection']['rate']
            assert row['passes']==str(fit['passes'])
            assert row['accepted']==str(fit.get('accepted',fit['passes']))
    assert not comparisons
    assert len(seen)==537 and totals['comparisons']==2848
    return dict(local_links=links,simulation_totals=totals)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    if sys.argv[1:] not in ([],['--record']):
        raise SystemExit('usage: python integrity.py [--record]')
    record=dict(sha256=inventory(),**structure())
    if sys.argv[1:]:
        INDEX.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    else:
        previous=json.loads(INDEX.read_text())
        for path,h in previous['sha256'].items():
            if record['sha256'].get(path)!=h:
                raise ValueError('changed or missing file '+path)
        assert previous==record,'unexpected file or changed report'
    print(len(record['sha256']),'files,',record['local_links'],'local links,',record['simulation_totals'])
