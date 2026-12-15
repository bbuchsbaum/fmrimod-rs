"""Materialize tables and a filterable, lossless numeric index of the archived decisions."""
import csv
import json
from pathlib import Path
import sys

from panel import CELLS,DESIGNS

ROOT=Path(__file__).resolve().parent
LABELS={'white':'Slow sinusoid','respiratory':'Rapid mixed task','cardiac':'40 s block',
        'faster':'Faster sinusoid','repeat4':'Four runs','repeat8':'Eight runs',
        'event':'Event task','oscillatory':'Block at TR 1.5 s','transfer30':'30 s block','transfer28':'28 s block'}
PANELS=['simulations','focus','bands','joint','alignment','folded']
SIZES=[111,52,66,115,58,135]
COUNTS=[613,364,330,460,406,675]
NAMES={'fixed':'Fixed template','fixed1':'Fixed template, bank 1','known':'Known shape',
       'directional':'Directional ARMA','old_hull':'19-shape envelope','fixed_hull':'Template envelope',
       'earlier':'New rule on 19 shapes','no_lines':'No periodic paths','population':'Population grid',
       'wider':'Extra backgrounds','cap45':'45% cap','informed':'First-session peaks',
       'assignment':'Assignment inversion','continuous':'Full box','lattice':'Lattice',
       'discrete':'Discrete lines','typical':'Narrow bands','wide':'Wide bands',
       'uniform':'Uniform','peak0':'Task peak, bank 0','peak1':'Task peak, bank 1',
       'mean0':'Mean, bank 0','mean1':'Mean, bank 1','balanced0':'Balanced, bank 0','balanced1':'Balanced, bank 1'}


def read(path):
    return json.loads(path.read_text())


def failure(m):
    reasons=[]
    if m['coverage']['wilson'][0]<.93:
        reasons.append('low coverage')
    if m['coverage']['wilson'][1]>.97:
        reasons.append('high coverage')
    if m['failure']['wilson'][1]>.01:
        reasons.append('delivery')
    if m['relative_width']['interval'][1]>1.25:
        reasons.append('width')
    if m['power']['2.8']['loss']['interval'][1]>.1:
        reasons.append('power')
    assert m['passes']==(not reasons)
    if not m.get('prepared',True):
        reasons.append('preparation failed')
    return ', '.join(reasons) or 'Pass'


def extract(panel,name,g,index,truth,row,key,m):
    r=dict(panel=panel,design=name,design_name=LABELS[name],rows=g['n'],df=g['df'],
           tr_seconds=g['tr'],case_index=index,case_label=truth,law=json.dumps(row['truth'],separators=(',',':')),
           method=key,seed='-'.join(map(str,row['seed'])),input_sha256=row['input_sha256'],
           covariance_sha256=row['covariance_sha256'],unit_gls_sd=row['unit'],
           absolute_effect=row.get('absolute_effect'),decision=failure(m),
           prepared=m.get('prepared',True),accepted=m.get('accepted',m['passes']))
    for k in ['attempts','success','paired','conditional_misses','joint','bias','sd',
              'mean_se','se_ratio','mean_width','median_width','coverage_pass','se_pass','precision_pass','passes']:
        r[k]=m[k]
    def interval(prefix,summary):
        if 'wilson' in summary:
            r[prefix+'_count']=summary['count']
            r[prefix]=summary['rate']
            ci=summary['wilson']
        else:
            r[prefix]=summary['value']
            ci=summary['interval']
        r[prefix+'_low'],r[prefix+'_high']=ci
    for field in ['failure','coverage','relative_width']:
        interval(field,m[field])
    for effect in ['1','2.8','4','absolute']:
        values=m['power'].get(effect)
        interval('rejection_'+effect,values['rejection'] if values else dict(count=None,rate=None,wilson=[None,None]))
        interval('loss_'+effect,values['loss'] if values else dict(value=None,interval=[None,None]))
    return r


def export(panels,folder):
    hashes=set()
    seeds=set()
    rows=[]
    for p,size,count in zip(PANELS,SIZES,COUNTS):
        cases=0
        start=len(rows)
        for name,study in panels[p].items():
            g=study['geometry']
            items=study['results']
            iterator=CELLS[name] if isinstance(items,dict) else range(len(items))
            for index,label in enumerate(iterator):
                r=items[label]
                assert r['input_sha256'] not in hashes and tuple(r['seed']) not in seeds
                hashes.add(r['input_sha256'])
                seeds.add(tuple(r['seed']))
                assert r['methods']['known']['coverage_pass']
                cases+=1
                for key,m in r['methods'].items():
                    assert m['attempts']==40000 and m['success']==40000
                    rows.append(extract(p,name,g,index,label if isinstance(label,str) else '',r,key,m))
        assert (cases,len(rows)-start)==(size,count),(p,cases,len(rows)-start)
    assert len(hashes)==sum(SIZES)
    with (folder/'estimates.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(seeds),'cases,',len(hashes)*40000,'datasets,',len(rows),'comparisons')


def table(lines,heads,body):
    def add(values):
        assert len(values)==len(heads)
        lines.append('| '+' | '.join(map(str,values))+' |')
    add(heads)
    add(['---']*len(heads))
    for row in body:
        add(row)
    lines.append('')


def limits(value,bounds,mul=100.,places=2):
    a,b=bounds
    return f'{value*mul:.{places}f} [{a*mul:.{places}f}, {b*mul:.{places}f}]'


def detailed(m,name):
    cov=m['coverage']
    width=m['relative_width']
    p=m['power']['2.8']
    return [name,limits(cov['rate'],cov['wilson']),limits(width['value'],width['interval'],1.,3),
            f"{p['rejection']['rate']*100:.2f}",limits(p['loss']['value'],p['loss']['interval']),failure(m)]


def display(v,mul=100.,digits=2):
    return f'{min(v)*mul:.{digits}f}–{max(v)*mul:.{digits}f}'


def grouped(name,study,method,ids):
    fits=[study['results'][i]['methods'][method] for i in ids]
    return [LABELS[name],NAMES[method],str(sum(f.get('accepted',f['passes']) for f in fits))+'/'+str(len(fits)),
            display([m['coverage']['rate'] for m in fits]),
            display([m['relative_width']['value'] for m in fits],1.,3),
            display([m['power']['2.8']['rejection']['rate'] for m in fits]),
            ', '.join(str(i) for i,m in zip(ids,fits) if not m.get('accepted',m['passes'])) or '—']


def render(panels,scans,staged):
    out=['# Detailed results','',
         'Generated by [tabulate.py](tabulate.py). [Download every estimate](results/estimates.csv) '
         'or open the linked JSON for each experiment. Each design and noise combination '
         'has 40,000 independent datasets. Methods, calibration banks and signal shifts '
         'reuse those datasets. All known-shape controls passed and every fit was delivered.','',
         'Entries in brackets are 95% limits. Coverage is in percent. Width is the ratio of '
         'mean full widths to Student GLS with known covariance shape and unknown scale. '
         'Rejection uses a shift of 2.8 true GLS SD. Loss is paired reference minus method '
         'rejection in percentage points. Read rejection as power only with acceptable '
         'coverage. The [decision rules](VALIDATION.md) use the unrounded limits. '
         'A separate diagnostic SE check is available in the CSV.','']
    header=['Method','Coverage (%)','Relative width','Rejection (%)','Loss (points)','Decision']
    main=panels['simulations']
    for name,truth,title in [('white','slow40','Two runs with 40% drift'),('respiratory','breath25','Rapid task with 25% breathing noise'),
                             ('white','white','Two runs with white noise')]:
        out.extend(['## '+title,''])
        ms=main[name]['results'][truth]['methods']
        order=['known','directional','old_hull','fixed_hull','earlier','fixed','fixed1','no_lines','population','wider','cap45']
        table(out,header,[detailed(ms[k],NAMES[k]) for k in order if k in ms])
    out.extend(['[Simulation records](results/simulations.json) include all 111 cases. '
                'The 19-shape and template envelopes use the earlier interval construction. '
                'The new rule on 19 shapes changes the construction while keeping the earlier list. '
                'Both envelopes and that 19-shape comparison protect finite lists.','',
                '## Changing task timing or run count','',
                'All rows below have 40% drift. The standardized effect changes with the design. '
                'For the last column the coefficient stays fixed at 2.8 times the original GLS SD. '
                'The task changes across rows. The fixed template uses bank 0 and bank 1.',''])
    rows=[]
    for name in ['white','faster','event','repeat4','repeat8']:
        p=main[name]['results']['slow40']
        m=[p['methods'][k] for k in ['fixed','fixed1']]
        row=[LABELS[name],f"{p['unit']:.4f}",f"{p['absolute_effect']:.4f}",
             display([x['coverage']['rate'] for x in m]),display([x['relative_width']['value'] for x in m],1.,3)]
        rows.append(row+[display([x['power'][effect]['rejection']['rate'] for x in m]) for effect in ['2.8','absolute']])
    table(out,['Design','GLS SD','Fixed effect','Coverage (%)','Relative width','Standardized (%)','Same coefficient (%)'],rows)
    out.extend(['## All primary-study checks','',
                'A pass requires the original template to pass in both banks. The designs have different '
                'sets of controls and deliberate stresses. Counts cannot rank these designs. '
                'Case names refer to [panel.py](panel.py). The identifier white for the slow design '
                'describes a legacy fixture. It does not specify the noise.',''])
    rows=[]
    for name in DESIGNS:
        p=main[name]
        g=p['geometry']
        misses=[label for label in CELLS[name] if not p['results'][label]['both_banks']]
        rows.append([LABELS[name],g['tr'],g['n'],g['df'],f"{len(p['results'])-len(misses)}/{len(p['results'])}",
                     ', '.join(misses) or '—'])
    table(out,['Design','TR (s)','Rows','DF','Passes','Misses'],rows)
    out.extend(['## Targeted training sensitivity','',
                'These rows use both independent banks of the [40%-focused objective](FOCUS.md). '
                'The cap is a hypothesis about long drift. [All 52 cases](results/focus.json) '
                'also include a replay of the original objective at both caps.',''])
    results=[]
    for name,truth in [('white','slow40'),('respiratory','breath25'),('white','moderate'),('white','slow11'),('white','slow60')]:
        f=panels['focus'][name]['results'][truth]['methods']
        for prefix,cap in [('fixed','60%'),('cap45','45%')]:
            vals=[f[prefix+'_focus'+str(i)] for i in range(2)]
            results.append([LABELS[name],truth,cap,display([v['coverage']['rate'] for v in vals]),
                            display([v['relative_width']['value'] for v in vals],1.,3),
                            display([v['power']['2.8']['rejection']['rate'] for v in vals]),
                            'Pass' if all(v['passes'] for v in vals) else 'Miss'])
    table(out,['Design','Truth','Cap','Coverage (%)','Relative width','Rejection (%)','Both banks'],results)
    headers=['Design','Method','Passes','Coverage (%)','Relative width','Rejection (%)','Failed rows']
    for section,title,text,designs,methods,ids in [
        ('bands','Continuous frequency bands','[Rows 5–16](BANDS.md) are 12 frequency checks for individual oscillators. '
         '[All 66 cases](results/bands.json) include other controls and frequency errors.',
         ['white','respiratory','cardiac'],['fixed','discrete','typical','wide'],range(5,17)),
        ('joint','Simultaneous components','[Rows 6–13](JOINT.md) are eight mixtures within the fixed-frequency box. '
         '[All 115 cases](results/joint.json) include different backgrounds and misspecified frequencies.',
         ['white','faster','event','cardiac','respiratory'],['fixed','lattice','continuous'],range(6,14)),
        ('alignment','Task-dependent frequencies','[Rows 5–16 and 22–28](ALIGNMENT.md) include the 12 checks and seven near the task frequency. '
         'The displayed methods protect the full bands. [All 58 cases](results/alignment.json) also compare discrete calibration.',
         ['cardiac','transfer30'],['uniform','peak0','peak1'],[*range(5,17),*range(22,29)])]:
        out.extend(['## '+title,'',text+' Ranges span the specified cases. Each row is scored separately.',''])
        table(out,headers,[grouped(name,panels[section][name],method,ids) for name in designs for method in methods])
    out.extend(['## Balancing the worst expected width','',
                '[Revised grid comparison](FOLDED.md) using two independent preparations per '
                'objective. A fit requires convergence as well as the original per-case conditions. '
                'The [135 new cases](results/folded.json) use 40,000 fresh outcomes each.',''])
    methods=['mean0','mean1','balanced0','balanced1']
    names=['cardiac','transfer30','transfer28']
    sets=[('Previous frequency and task checks',[*range(5,17),*range(22,29)]),
          ('New stratified frequencies',range(29,45)),
          ('Original examples and controls',range(5)),
          ('Outside-family stresses',range(17,22))]
    pairs=[]
    for name in names:
        rows=panels['folded'][name]['results']
        for objective in ['mean','balanced']:
            summary=[LABELS[name],objective.capitalize()]
            for _,ids in sets:
                passed=sum(all(rows[i]['methods'][objective+str(j)]['accepted'] for j in range(2))
                           for i in ids)
                summary.append(f'{passed}/{len(ids)}')
            pairs.append(summary)
    out.extend(['Each count requires that the **same case pass in both banks**. '
                'The primary comparison requires 19/19 in the balanced rows on the first two '
                'designs. Transfer additionally requires 19/19 on the 28 s design and 16/16 '
                'new cases on all three. Controls and stresses are shown separately.',''])
    table(out,['Design','Objective','Frequency and task','New frequencies','Controls','Stresses'],pairs)
    for title,ids in sets:
        out.extend(['### '+title,''])
        table(out,headers,[grouped(n,panels['folded'][n],m,ids) for n in names for m in methods])
    timings=[]
    for name in names:
        for i,bank in enumerate(panels['folded'][name]['preparation']):
            g=bank['guard']
            timings.append([LABELS[name],i,len(bank['grid']),g['nodes'],
                            ' / '.join('yes' if fit['success'] else 'no' for fit in bank['optimizer']),
                            ' / '.join(f'{f:.4f}' for f in g['scales']),f"{bank['seconds']:.1f}"])
    out.extend(['### Shared preparation cost','',
                'Each pair of objectives uses one set of Gaussian endpoint projections. '
                'The times include both training objectives and continuous calibration.',''])
    table(out,['Design','Bank','Fitted shapes','Nodes','Converged (mean / balanced)',
               'Multipliers (mean / balanced)','Seconds'],timings)
    out.extend(['## Computation for the continuous extensions','',
                'These are elapsed preparation times from the experiments, once per design and '
                'bank, with other workers active. They include training and nested calibration '
                'on the same fit. Nodes count evaluations including any repeats. '
                'The multiplier expands the learned half-width. These times exclude application.',''])
    costs=[]
    def cost(name,kind,bank,stats):
        costs.append([LABELS[name],kind,bank,stats['nodes'],f"{stats['multiplier']:.4f}",f"{stats['seconds']:.1f}"])
    for key in ['bands','joint','alignment']:
        for name,p in panels[key].items():
            rec=p['preparation']
            if key=='alignment':
                for bank,item in rec.items():
                    cost(name,'Alignment',NAMES[bank],item['levels']['wide'])
            elif key=='bands':
                cost(name,'Wide bands','Uniform',rec['levels']['wide'])
            else:
                cost(name,'Joint box','Lattice',rec['continuous'])
    table(out,['Design','Extension','Fit','Nodes','Multiplier','Seconds'],costs)
    out.extend(['## Public recordings','',
                'Equal-weight means over the same 32 people, with paired 95% participant bootstrap '
                'limits. Each person contributes 256 locations. The injection adds 0.5 units to the '
                'coefficient of the normalized block predictor or the generated assignment predictor. '
                'Widths are in coefficient units. Resting-data detections and injection sensitivity '
                'cannot identify real task coverage or power. [Acquisition](PUBLIC.md) and '
                '[participant records](results/external.json).',''])
    def fields(row):
        return [limits(row[k]['mean'],row[k]['interval'],mult,prec) for k,mult,prec in [
                ('rejection',100,2),('injected',100,2),('width',1,3)]]
    summary=scans['summary']
    rows=[]
    for task,p in summary.items():
        for k in ['fixed','informed','population','directional','old_hull','assignment']:
            if k in p['methods']:
                rows.append([task.capitalize(),NAMES[k],*fields(p['methods'][k])])
    table(out,['Task','Method','Pseudo-task (%)','With injection (%)','Width'],rows)
    out.extend(['### Paired differences from the fixed template','',
                'Each entry subtracts the fixed-template value within each person before resampling.',''])
    rows=[]
    for task,p in summary.items():
        for k in ['informed','population','directional','old_hull','assignment']:
            if k in p['paired_vs_fixed']:
                rows.append([task.capitalize(),NAMES[k],*fields(p['paired_vs_fixed'][k])])
    table(out,['Task','Method','Pseudo-task (points)','With injection (points)','Width change'],rows)
    out.extend(['### How often the reference frequencies fit the recording','',
                'This descriptive check uses raw peripheral frequencies and the same recordings '
                'that suggested the band widths. It cannot validate future limits. '
                'Counts use only participants with both peaks measured.',''])
    body=[]
    for k,(name,center,half) in enumerate([('Breathing',.286,.05),('Pulse',1.016,.075)]):
        pairs=[(r['first'][k],r['second'][k]) for r in staged['records']
               if r['first'][k] is not None and r['second'][k] is not None]
        fixed=sum(abs(second-center)<=half+1.e-12 for _,second in pairs)
        prior=sum(abs(second-first)<=half+1.e-12 for first,second in pairs)
        body.append([name,len(pairs),f'±{half:g}',fixed,prior])
    table(out,['Channel','Pairs','Half-width (Hz)','In fixed band','In first-session band'],body)
    return '\n'.join(out)


def main(source,dest):
    if not __debug__:
        raise RuntimeError('enable assertions')
    panels={s:read(source/(s+'.json'))['panel'] for s in PANELS}
    scans=read(source/'external.json')
    (dest/'results').mkdir(exist_ok=True,parents=True)
    export(panels,dest/'results')
    (dest/'TABLES.md').write_text(render(panels,scans,read(source/'staged.json')))


if __name__=='__main__':
    main(ROOT/'results',Path(sys.argv[1]))
