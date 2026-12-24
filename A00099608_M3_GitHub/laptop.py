"""Run on the student's laptop to generate the hardware-specific report."""
from verify import run
from report import build
from inference import ROOT
if __name__=='__main__':
    print('Run this measurement only on the laptop used for the demonstration.')
    print('Close other CPU-heavy applications before proceeding.')
    if input('Are you running on that laptop? [y/N] ').lower().strip() not in ('yes','y'):
        raise SystemExit('No new report created.')
    import json
    data=run(laptop=True)
    old=json.loads((ROOT/'evidence/run.json').read_text())
    if (old['config_hash']!=data['config_hash'] or
        [x['sha256'] for x in data['external']]!=[x['sha256'] for x in old['external']] or
        any(r['decision']!=s['decision'] or abs(r['score']-s['score'])>0.00005
            for r,s in zip(data['external'],old['external']))):
        raise RuntimeError('Model or results differ from the original screenshots. Review evidence/laptop.json and recapture the interface.')
    out=ROOT/'A00099608_Milestone3_Laptop.pdf'
    build(data,out)
    print('Created',out)
