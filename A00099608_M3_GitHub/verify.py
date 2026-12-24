"""Send multipart requests through Flask and save measured values."""
from pathlib import Path
from io import BytesIO
import json, hashlib, platform, statistics, os, time, sys
from inference import ROOT, CATEGORIES, LIMIT
from app import app
import torch, PIL, torchvision

def cpu_name():
    if Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if 'model name' in line: return line.split(':',1)[-1].strip()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    return platform.processor() or platform.machine()

def run(laptop=False):
    directory=ROOT/'evidence'
    client=app.test_client()
    def post(data,name,category,expected=200):
        res=client.post('/predict',data={'category':category,'image':(BytesIO(data),name)})
        if res.status_code!=expected: raise RuntimeError(str((name,res.status_code,res.get_json().get('error'))))
        out=res.get_json()
        if expected==200:
            assert out.pop('heatmap').startswith('data:image/png;base64,')
        return out
    report=dict(cpu=cpu_name(),system=platform.system()+' '+platform.release(),python=platform.python_version(),
                torch=str(torch.__version__),vision=str(torchvision.__version__),pillow=PIL.__version__,
                threads=torch.get_num_threads(),laptop=laptop,date=time.strftime('%Y-%m-%d %H:%M:%S %z'),
                config_hash=hashlib.sha256((ROOT/'models/config.json').read_bytes()).hexdigest(),
                parity=[],external=[],invalid=[])
    private=(ROOT/'private_probes').is_dir()
    if laptop and not private:
        raise RuntimeError('For the PDF use the full working ZIP with private_probes. A clean clone can use verify.py for public parity.')
    report['reference_set']='private validation' if private else 'public photos'
    print('Parity set',report['reference_set'])
    refs=json.loads((directory/('reference.json' if private else 'external_reference.json')).read_text())
    if [r['category'] for r in refs]!=list(CATEGORIES): raise RuntimeError('Expected three notebook reference rows')
    for item in refs:
        c=item['category']
        path=ROOT/'private_probes'/f'{c}.png' if private else ROOT/'examples'/f'{c}.jpg'
        if not path.exists():
            raise FileNotFoundError('Use the full private ZIP or regenerate private_probes with notebooks/M3_Export.ipynb')
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['sha256'], 'Probe bytes changed'
        out=post(raw,path.name,c)
        match=(out['decision']==item['decision'] and all(f"{out[k]:.3f}"==f"{item[k]:.3f}" for k in ('score','p_proxy','tail')))
        report['parity'].append(dict(reference=item,app=out,passed=match))
        print('Parity',c,round(out['score'],6),out['p_proxy'],out['tail'],match)
    for name,raw,category,code in [('bad.txt',b'bad file','bottle',400),('bad.png',b'bad data','capsule',400),
                                    ('empty.jpg',b'','bottle',400),('big.png',b'0'*(LIMIT+100000),'bottle',413),
                                    ('unknown.jpg',b'img','invalid',400)]:
        message=post(raw,name,category,code)['error']
        report['invalid'].append(dict(file=name,code=code,message=message))
        print(name,code,message)
    assert client.post('/predict').status_code==400
    assert client.get('/').status_code==200
    for c in CATEGORIES:
        path=ROOT/'examples'/f'{c}.jpg'
        raw=path.read_bytes()
        result=post(raw,path.name,c)
        result.update(file=path.name,sha256=hashlib.sha256(raw).hexdigest())
        report['external'].append(result)
        print('External',c,result['score'],result['decision'],result['confidence'])
    sample=(ROOT/'examples/capsule.jpg').read_bytes()
    for _ in range(3):post(sample,'capsule.jpg','capsule')
    times=[post(sample,'capsule.jpg','capsule')['ms'] for _ in range(15)]
    report.update(times=times,single_ms=times[0],median_ms=statistics.median(times),mean_ms=statistics.mean(times))
    file=directory/('laptop.json' if laptop else ('run.json' if private else 'public_run.json'))
    file.write_text(json.dumps(report,indent=2))
    print('Single prediction %.3f ms, median %.3f ms'%(times[0],report['median_ms']))
    if not all(row['passed'] for row in report['parity']):raise RuntimeError('Parity mismatch. See '+str(file))
    return report

if __name__=='__main__':run()
