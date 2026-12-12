"""Illustrate the design-only variance calculation using the recorded oscillator choices."""
from html import escape
import json
from pathlib import Path
import sys

import numpy as np
from alignment import NAMES,design
from physical import Fit,pulse

ROOT=Path(__file__).resolve().parent


def profile(g,plan):
    # Variance of the background GLS coefficient with 30% of marginal
    # variance moved from that background into a damped oscillator.
    fit=Fit(g,g.cov(pulse(0.,0.)))
    variance=fit.unit**2
    def at(freq):
        return (fit.g@g.cov(pulse(.30,freq))@fit.g)/variance
    point=plan['point']
    peak=point['peak']
    np.testing.assert_allclose(variance,point['background'],rtol=1.e-11,atol=1.e-11)
    np.testing.assert_allclose(at(peak),.70+.30*point['variance']/variance,rtol=1.e-11,atol=1.e-11)
    samples=[(abs(f-round(f*g.tr)/g.tr),at(f)) for f in plan['fit']]
    for f,y in samples:
        np.testing.assert_allclose(at(f),y,atol=1.e-11,rtol=1.e-11)
    freq=np.linspace(point['lo'],point['hi'],241)
    return samples,(peak,at(peak)),[(f,at(f)) for f in freq]


def plot(panel):
    ink='#15293f'
    gray='#475c72'
    green='#006e64'
    orange='#b94c11'
    grid='#dae2e9'
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="480" viewBox="0 0 1120 480" role="img" aria-labelledby="t d">',
           '<title id="t">Where pulse fluctuations line up with the task</title>',
           '<desc id="d">A seven-frequency grid misses the highest variance near 0.025 Hz for 40-second blocks. For 30-second blocks it nearly hits the peak near 0.033 Hz.</desc>',
           '<rect width="1120" height="480" fill="white"/>']
    def text(x,y,label,size=15,tone=ink,weight=400,pos='start'):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{pos}" font-family="Helvetica,Arial,sans-serif" '
                     f'font-size="{size}" font-weight="{weight}" fill="{tone}">{escape(label)}</text>')
    def line(x,y,end,stop,color,width=1):
        lines.append(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{stop}" stroke="{color}" stroke-width="{width}"/>')
    text(28,38,'When the pulse aliases into the task frequency',25,ink,700)
    text(28,68,'Relative variance of the same contrast estimate after replacing 30% of its background noise with a damped pulse.',16,gray)
    for i,name in enumerate(NAMES):
        g=design(i)
        plan=panel[name]['preparation']['peak0']['plans']['pulse']
        points,(peak,value),data=profile(g,plan)
        left=73+551*i
        right=left+448
        heading=['40 s blocks, TR 2 s','30 s blocks, TR 3 s'][i]
        text(left,108,heading,18,ink,600)
        def x(f):
            return left+448*f/.091
        def y(v):
            return 353.-(v-.75)*174.
        for tick in [.8,1.,1.2,1.4,1.6,1.8,2.]:
            level=y(tick)
            text(left-12,level+4,f'{tick:.1f}×',13,gray,400,'end')
            line(left,level,right,level,'#92a5b6' if tick==1. else grid,1.6 if tick==1. else 1)
        for f in [.0,.02,.04,.06,.08]:
            text(x(f),380,f'{f:.2f}',13,gray,400,'middle')
        path=' '.join(f'{x(f):.2f},{y(v):.2f}' for f,v in data)
        lines.append(f'<polyline fill="none" stroke="{green}" stroke-width="3.3" points="{path}"/>')
        for f,v in points:
            lines.append(f'<circle cx="{x(f)}" cy="{y(v)}" r="5.5" stroke="white" stroke-width="1.8" fill="{orange}"/>')
        # An open ring keeps the nearby sampled point visible on the second design.
        lines.append(f'<circle cx="{x(peak)}" cy="{y(value)}" r="11" fill="none" stroke="{ink}" stroke-width="2"/>')
        offset=x(peak)+30
        line(x(peak)+12,y(value),offset-6,y(value),gray)
        text(offset,y(value)+5,f'{peak:.4f} Hz, {value:.2f}×',15,ink,600)
        text(left,410,'Frequency after sampling (Hz)',15,gray)
    lines.append(f'<circle cx="36" cy="450" r="5" fill="{orange}"/>')
    text(52,455,'Seven original fitting frequencies',15,gray)
    lines.append(f'<circle cx="345" cy="450" r="8" stroke="{ink}" stroke-width="2" fill="none"/>')
    text(364,455,'Peak chosen from the design',15,gray)
    line(656,450,684,450,green,3)
    text(697,455,'Model prediction from timing alone',15,gray)
    return '\n'.join([*lines,'</svg>',''])


if __name__=='__main__':
    data=json.loads((ROOT/'results/alignment.json').read_text())
    Path(sys.argv[1]).write_text(plot(data['panel']))
