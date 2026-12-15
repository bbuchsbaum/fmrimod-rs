"""Render a vector comparison from the original paired confirmation outcomes."""
import json
from html import escape
from pathlib import Path
import sys


def render(data):
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="798" viewBox="0 0 1230 798" role="img" aria-labelledby="title desc">',
         '<title id="title">Coverage, interval width and power on paired data</title>',
         '<desc id="desc">On the slow task the physical model meets both goals for white noise and misses the power goal for slow drift. On the rapid task it meets both goals with the original breathing mixture. Values use the first independent calibration bank.</desc>']
    ink='#14283e'
    gray='#475b70'
    teal='#006c61'
    orange='#a54617'
    def rect(x,y,w,h,fill,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
    def text(x,y,value,size=15,color=ink,wt=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Helvetica,Arial,sans-serif" font-weight="{wt}" font-size="{size}" text-anchor="{anchor}">{escape(value)}</text>')
    def rule(x1,x2,y,color,width=1):
        out.append(f'<line x1="{x1}" x2="{x2}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="{width}"/>')
    rect(0,0,1230,798,'#ffffff',14)
    text(30,39,'What does protection cost?',26,ink,700)
    text(30,67,'Each group uses the same 40,000 datasets for all methods. The shaded regions mark the coverage and width targets.',16,gray)
    text(30,110,'Method',15,gray,600)
    axes=[(250,84.,100.,'Coverage (%)'),(552,.8,2.7,'Mean width / known'),(854,0.,90.,'Rejection with signal (%)')]
    for left,low,high,label in axes:
        text(left,110,label,15,gray,600)
    text(1200,110,'Decision',15,gray,600,'end')
    labels={'known':'Known shape','directional':'Directional ARMA',
            'old_hull':'19-shape envelope','fixed':'Fixed template'}
    panels=[('white','slow40','Slow task with mixed drift'),('white','white','Slow task with white noise'),
            ('respiratory','breath25','Rapid task with respiratory noise')]
    for j,(task,truth,title) in enumerate(panels):
        y0=128+191*j
        rect(22,y0,1186,31,'#e9eff4',5)
        text(30,y0+21,title,16,ink,600)
        methods=data['panel'][task]['results'][truth]['methods']
        for i,(method,name) in enumerate(labels.items()):
            row=y0+56+34*i
            m=methods[method]
            if method=='fixed':
                rect(23,row-20,1184,31,'#f3f7f7',4)
            text(30,row,name,16,ink,600 if method=='fixed' else 400)
            ok=m['passes']
            metrics=[m['coverage']['rate']*100,m['relative_width']['value'],m['power']['2.8']['rejection']['rate']*100]
            limits=[(93.,97.),(.8,1.25),None]
            for col,(start,lo,hi,_) in enumerate(axes):
                def at(x): return start+186*(x-lo)/(hi-lo)
                value=metrics[col]
                assert lo<=value<=hi
                if limits[col] is not None:
                    a,b=limits[col]
                    rect(at(a),row-14,at(b)-at(a),19,'#d4ebe8',2)
                rule(at(lo),at(hi),row-4,'#bfccd4')
                tone=gray if method=='known' else (teal if ok else orange)
                if col==2 and not m['coverage_pass']:
                    tone='#687886'
                out.append(f'<circle cx="{at(value)}" cy="{row-4}" r="5.3" fill="{tone}"/>')
                value_text=f'{value:.2f}' if col==1 or (col==0 and value>99.94) else f'{value:.1f}'
                text(start+247,row,value_text,16,tone,600,'end')
            label='Reference' if method=='known' else ('Pass' if ok else 'Miss')
            text(1199,row,label,15,gray if method=='known' else (teal if ok else orange),600,'end')
    for col,(start,lo,hi,_) in enumerate(axes):
        for t in [[84,90,95,100],[.8,1.25,2.,2.7],[0,30,60,90]][col]:
            text(start+186*(t-lo)/(hi-lo),693,f'{t:g}',12,gray,400,'middle')
    rule(24,1206,705,'#d6dfe5')
    text(30,730,'A pass requires the uncertainty limits for coverage, delivery, width and paired power loss to meet the prespecified thresholds.',15,gray)
    text(30,754,'Rejection is measured after an effect of 2.8 known GLS standard deviations. A liberal test inflates this rate.',15,gray)
    text(30,778,'The template uses calibration bank 0. The second bank gives the same three decisions. The complete results include both banks.',15,gray)
    return '\n'.join(out+['</svg>',''])


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    data=json.loads((root/'results/simulations.json').read_text())
    Path(sys.argv[1]).write_text(render(data))
