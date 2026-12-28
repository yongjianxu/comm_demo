"""Produce a self-contained per-adapter viewer from audited raw captures."""
import argparse, csv, json
from pathlib import Path
from report import read_trace,unwrap_total,diffs,total_factor

def trace(file, info, quality, label):
    columns=read_trace(file)
    t=columns[1]
    # Preserve total bytes per display interval. Limit the number of points per
    # adapter without using rounded rates to compute reported means.
    stride=max(1,(len(t)-2)//800+1)
    indices=list(range(0,len(t)-1,stride))+[len(t)-1]
    x=[round((t[i]-t[0])/1e6,3) for i in indices]
    factor=total_factor(quality['host'],info)
    has_payload=columns[5] is not None
    curves=[]
    for j,link in enumerate(info['links']):
        if has_payload: curves.extend([(f"GPU {link['gpu']} → CX8",5+j*4),(f"CX8 → GPU {link['gpu']}",6+j*4)])
    curves.extend([('Port 0 RX',11),('Port 0 TX',12),('Port 1 RX',13),('Port 1 TX',14)])
    for j,link in enumerate(info['links']):
        curves.extend([(f"GPU {link['gpu']} → CX8",3+j*4),(f"CX8 → GPU {link['gpu']}",4+j*4)])
    series=[]
    for name,pos in curves:
        col=columns[pos]
        if pos in (3,4,7,8):
            col=unwrap_total(col,diffs(t))
            if factor and col is not None:
                col=[v*factor for v in col]
        elif pos in (5,9) and any(b<a for a,b in zip(col,col[1:])):
            col=unwrap_total(col,diffs(t),39)
        reason=None
        if quality['status']!='ok':
            reason='Capture flagged'
        elif col is None:
            reason='Unverified counter jump'
        elif any(b<a for a,b in zip(col,col[1:])):
            reason='Counter decreased'
        elif col[0]==col[-1] and pos in (5,6,9,10):
            reason='Flat · unverified'
        y=[] if reason else [round((col[b]-col[a])/(t[b]-t[a]),5) for a,b in zip(indices,indices[1:])]
        series.append(dict(name=name,y=y,reason=reason,avg=None if reason else (col[-1]-col[0])/(t[-1]-t[0])))
    return dict(payload=has_payload,calibrated=bool(factor),label=label,host=quality['host'],pf=quality['pf'],bdf=info['bdf'],fw=info['firmware'],
                x=x,stride=stride,series=series,n=len(t),ms=quality['mean_ms'],status=quality['status'])

def build(folder):
    base=folder/'telemetry' if (folder/'telemetry').is_dir() else folder
    with (base/'quality.csv').open() as f:
        rows=list(csv.DictReader(f))
    data=[]
    for q in rows:
        host=base/q['node']
        info=json.loads((host/'topology.json').read_text())['devices'][q['pf']]
        data.append(trace(host/q['pf']/('%04d.csv'%int(q['cycle'])),info,q,q['label']))
    template=Path(__file__).with_name('viewer.html').read_text()
    target=folder/'timeline.html'
    target.write_text(template.replace('/*DATA*/',json.dumps(data,separators=(',',':'),allow_nan=False).replace('<','\\u003c')))
    print(target)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
