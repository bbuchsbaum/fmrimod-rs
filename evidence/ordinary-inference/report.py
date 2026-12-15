"""Render the stored counts and effect-scale summaries without refitting."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
LABELS=['White noise','ARMA(.45, .25)','ARMA(.70, −.20)','ARMA(.80, .60)','AR(.40)','AR(.95)',
        'Block, ARMA(.80, .60)','Event, ARMA(.80, .60)','ARMA(.963, −.135)','Near cancellation',
        'AR(.99)','Short block run','Rapid events, TR 0.5 s','Slow events, two runs','Multiband, TR 0.8 s',
        'Mixed task, two runs','20-minute block run','10-minute rapid events','FIR contrast',
        'Four block runs','Eight slow-event runs']


def read(name):
    return json.loads((ROOT/'results'/(name+'.json')).read_text())


def figure(primary):
    dark='#142d44'
    teal='#00695f'
    ochre='#a74519'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="1080" viewBox="0 0 1080 1080" role="img" aria-labelledby="title desc">',
           '<title id="title">Pointwise 95% coverage on 21 independent simulation panels</title>',
           '<desc id="desc">Each panel has 20,000 targets. The calibrated method passed on every tested panel. Conditional fits passed on fourteen. Separate stress tests failed.</desc>',
           '<rect x="0" y="0" width="1080" height="1080" fill="#ffffff"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']
    def txt(x,y,label,size=15,fill=dark,weight=400,anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{label}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        parts.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y,color):
        parts.append(f'<circle cx="{x}" cy="{y}" r="4.3" fill="{color}"/>')
    def pos(percent): return 291+53*(percent-88)
    txt(27,41,'How often did 95% intervals cover the true contrast?',28,dark,700)
    txt(28,70,'20,000 independent datasets per primary case. Each pair uses the same outcomes and selected GLS estimate.',16)
    dot(34,101,ochre)
    txt(47,106,'Conditional',15,ochre,700)
    dot(168,101,teal)
    txt(181,106,'Calibrated',15,teal,700)
    txt(294,106,'Whiskers show 95% Wilson limits. The shaded band is the 93–97% coverage criterion.',15)
    parts.append(f'<rect x="{pos(93)}" y="145" width="212" height="779" fill="#def2ed"/>')
    for tick in range(88,99):
        line(pos(tick),145,pos(tick),924,'#598684' if tick==95 else '#d3dce3',2 if tick==95 else 1)
        txt(pos(tick),136,str(tick)+'%',13,dark,600,'middle')
    txt(27,136,'Design or generating noise',14,dark,700)
    txt(944,136,'Conditional',14,ochre,700,'end')
    txt(1050,136,'Calibrated',14,teal,700,'end')
    for j,(label,panel) in enumerate(zip(LABELS,primary,strict=True)):
        y=165+37*j
        line(26,y+18,1054,y+18,'#e8edf0')
        txt(27,y+5,label)
        for result,color,dy,x in [(panel['conditional'],ochre,-5,944),(panel['banks'][0]['results'],teal,5,1050)]:
            coverage=result['coverage']
            left,right=coverage['wilson']
            line(pos(100*left),y+dy,pos(100*right),y+dy,color,2)
            dot(pos(100*coverage['rate']),y+dy,color)
            txt(x,y+5,format(coverage['rate'],'.2%'),15,color,600,'end')
    txt(28,967,'All 21 primary cases passed with calibration. The conditional interval passed 14.',21,dark,700)
    txt(28,1003,'The chart shows the first calibration run. Each case had to pass across three independent sets of simulated draws.',16)
    txt(28,1033,'The rule also required reliable delivery and accurate mean SE. Separate stress tests found failures with mixed spectra.',16)
    return '\n'.join(parts+['</g></svg>',''])


def pct(v,decimals=2):
    return f"{v*100:.{decimals}f}"


def estimates(cases):
    text=['| Case | Known | Conditional | Calibrated [95% limits] | Mean SE / SD | Width ratio | Power | Gate |',
          '|---|---:|---:|---:|---:|---:|---:|:---:|']
    for row in cases:
        known=row['known']
        bank=row['banks'][0]['results']
        ci=bank['coverage']
        a,b=ci['wilson']
        power=pct(bank['power']['2.8']['rate'],1) if 'power' in bank else '—'
        status='pass' if row['all_pass'] else 'fail'
        text.append(f"| {row['cell']['id']} | {pct(known['coverage']['rate'])} | {pct(row['conditional']['coverage']['rate'])} | "
                    f"{pct(ci['rate'])} [{pct(a)}, {pct(b)}] | {bank['se_ratio']:.3f} | "
                    f"{bank['mean_width']/known['mean_width']:.2f} | {power} | {status} |")
    return text


def write():
    cases=read('confirmation')['cells']
    primary=[r for r in cases if r['cell']['arm']=='primary']
    stress=[r for r in cases if r['cell']['arm']=='stress']
    text=['# Pointwise interval results','',
        'The [matrix](results/matrix.json) defines each case. [All counts](results/confirmation.json) include the three calibration banks for each primary case, all independent tail runs and the separate-run comparison. See the [frozen rules](CONFIRMATION.md).','',
        'Coverage and power are percentages. The tables show the first calibration bank with Wilson limits. Width is mean full interval width divided by the corresponding known-covariance mean width. Power is the rejection rate at 2.8 known-covariance SD. The primary gate requires the known control and all three calibrated banks to pass on coverage, delivery and mean SE. Known, conditional and calibrated fits delivered every synthetic target.','',
        '## Primary Gaussian cells','',
        '![Coverage and Wilson limits for each primary case](coverage.svg)','',
        *estimates(primary),'','## Stress cells','',
        'Each stress row used one bank. The last column applies the same numerical criteria for comparison only. For hrf_delay and task_locked the reference is the intended effect under a deliberately wrong fitted mean. Correct covariance cannot correct that bias.','',
        *estimates(stress),'','## Tail probabilities','',
        'Each row uses 200,000 targets. Percentages in brackets are Wilson limits. Each calibrated column reuses the outcomes with a fresh calibration bank. A pass also requires the known-shape positive control.','',
        '| Case | Nominal | Known | Conditional | Bank 1 | Bank 2 | Bank 3 | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|:---:|']
    for row in cases:
        if row['cell']['arm']!='tail': continue
        for j,level in enumerate(['1%','0.1%'],1):
            cells=[row['cell']['id'],level]
            for stats in [row['known'],row['conditional'],*[a['results'] for a in row['banks']]]:
                r=stats['rejection'][j]
                lo,hi=r['wilson']
                cells.append(f"{pct(r['rate'],3)} [{pct(lo,3)}, {pct(hi,3)}]")
            cells.append('pass' if row['tails_pass'][j-1] else 'fail')
            text.append('| '+' | '.join(cells)+' |')
    text+=['','## Public resting data','',
        'All 24 subjects contributed. Subject-weighted percentages use paired subject bootstrap limits. The selected GLS fit was repeated after adding 0.5 times the task regressor to each target. Local pooling and assignment inversion use the equivalent translated interval. Widths use the percent-change coefficient scale for each task.','',
        '| Pseudo-task | Method | Rejection [95% limits] | After injection [95% limits] | Mean width |',
        '|---|---|---:|---:|---:|']
    for name,row in read('external')['aggregate'].items():
        for method,measures in row['methods'].items():
            def cell(k):
                a,b=measures[k]['interval']
                return f"{pct(measures[k]['mean'])} [{pct(a)}, {pct(b)}]"
            text.append(f"| {name} | {method} | {cell('rejection')} | {cell('injected')} | {measures['width']['mean']:.3f} |")
    text+=['','Directional means calibrated selected GLS. Local means common restricted likelihood on a 13-voxel patch. One patch had no usable local comparison in each task. All other methods delivered every eligible target. Assignment inversion was used only with the genuine randomization of the synthetic labels. [Public summaries and paired differences](results/external.json).','',
           '## Separate finite-family experiment','',
           'The [supplement](SUPPLEMENT.md) uses a prespecified covariance list. These 18 cases use fresh synthetic outcomes after the original failure analysis. Coverage is a percentage. Width is relative to the known-scale Student width. The guarantee is limited to the listed Gaussian shapes.','',
           '| Design | Generating law | Listed | Coverage | Width ratio | Power |',
           '|---|---|:---:|---:|---:|---:|']
    for group in read('finite')['studies']:
        name={'white':'sinusoid','respiratory':'rapid mixed','oscillatory':'block'}[group['design']]
        for cell in group['inputs']:
            law=cell['label']
            if isinstance(law,list): law='ARMA('+', '.join(map(str,law))+')'
            text.append(f"| {name} | {law} | {'yes' if cell['listed'] else 'no'} | {pct(cell['coverage']['rate'])} | {cell['relative_to_oracle']:.2f} | {pct(cell['power']['rate'])} |")
    return {'coverage.svg':figure(primary),'RESULTS.md':'\n'.join(text)+'\n'}


if __name__=='__main__':
    for name,data in write().items():
        if sys.argv[1:]==['--check']: assert (ROOT/name).read_text()==data
        else: (ROOT/name).write_text(data)
