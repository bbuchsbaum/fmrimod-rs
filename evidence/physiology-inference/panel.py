"""Prespecified experiment. Truth labels are never passed to the estimator."""
from physical import line, pulse, slow

M = 40000
BLOCK = 2048
BANKS = (0,1)
DESIGNS = ['white','respiratory','cardiac','faster','repeat4','repeat8','event','oscillatory']
COMPONENTS = {
    'slow40':'long','breath25':'resp','pulse30':'alias',
    'white':(0.,0.),'moderate':(.4,0.),'persistent':(.95,0.),
    'pink':'pink','fractional':'fractional',
    'slow11':slow(.11),'slow34':slow(.34),'slow53':slow(.53),'slow60':slow(.60),
    'breath19':line(.19,.286),'breath34':line(.34,.286),'pulse23':pulse(.23,1.016),
    'slow75':slow(.75),'shift_short':slow(.60,2.75,50.),'shift_both':slow(.38,2.6,69.),
    'white_slow':'persistent_white','white_both':'long_short',
    'breath_small':line(.25,.2985),'breath_gap':line(.25,.303),
    'breath_other':line(.25,.360),'breath_low':line(.31,.181),
    'breath_tau':line(.25,.286,24.),'breath_high':line(.48,.237),
    'pulse_small':pulse(.30,1.041),'pulse_gap':pulse(.30,1.067),
    'pulse_other':pulse(.30,.94),'pulse_slow_alias':pulse(.30,1.006),
    'combined':('sum',(.25,0.,0.),(.25,3.,0.),(.12,60.,0.),(.23,14.,.274),(.15,18.,1.039)),
    'combined2':('sum',(.32,0.,0.),(.22,4.,0.),(.06,50.,0.),(.25,12.,.286),(.15,18.,1.016)),
    'state':'change','scale':'scale','osc':'osc','order2':'order2',
}
CONTROLS = ['white','moderate','persistent','pink','fractional']
DRIFT = ['slow11','slow34','slow53','slow60']
DRIFT_MISS = ['slow75','shift_short','shift_both','white_slow','white_both']
RESP_MISS = ['breath_small','breath_gap','breath_other','breath_low','breath_tau','breath_high']
PULSE_MISS = ['pulse_small','pulse_gap','pulse_other','pulse_slow_alias']
MIXED = ['combined','combined2']
CELLS = {
    'white': ['slow40']+CONTROLS+DRIFT+['breath25','pulse30']+DRIFT_MISS+PULSE_MISS+MIXED
             +['state','scale','order2'],
    'respiratory': ['breath25']+CONTROLS+['breath19','breath34','pulse30','slow40']+RESP_MISS
                   +PULSE_MISS+MIXED+['white_slow','white_both','state','scale'],
    'cardiac': ['pulse30','pulse23','breath25','slow40']+PULSE_MISS+MIXED,
    'oscillatory': ['osc','breath25','pulse30','pulse_gap','combined'],
}
for name in ('faster','repeat4','repeat8','event'):
    CELLS[name] = ['slow40']+CONTROLS+['slow34','slow53','white_slow','shift_short','combined']

PRIMARY = {'white':'slow40','respiratory':'breath25'}
MODES = {n:['fixed'] for n in DESIGNS}
for n in PRIMARY:
    MODES[n] += ['population','wider','earlier','no_lines']
MODES['white'] += ['cap45']
MODES['cardiac'] += ['population']
assert set(CELLS)==set(DESIGNS)
for ids in CELLS.values():
    assert len(set(ids))==len(ids) and set(ids)<=set(COMPONENTS)
