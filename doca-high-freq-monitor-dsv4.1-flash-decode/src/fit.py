"""Fit the two total counters from controlled transfers and check independent sizes."""
from pathlib import Path
from statistics import median, quantiles
from itertools import combinations
import argparse, json
from report import audit,table,require
from agent import COUNTER_TYPES

FIT=[64,96,128,160,192,256,384,512,1024,4096,5120,65536,1048576]
CHECK=[104,5296,10240,47664,81920]

def observations(folder,sizes):
    health,links,_=audit(folder)
    require(all(q['status']=='ok' for q in health),'Sampling quality needs review')
    require(len(health)==8*3*(1+2*len(sizes)),'Missing captures')
    metadata={}
    for node in ('head','worker'):
        topo=json.loads((folder/node/'topology.json').read_text())
        # Older four-counter runs stored a Boolean instead of the counter names.
        if 'counter_types' in topo:
            require(topo['counter_types']==COUNTER_TYPES,'Unexpected calibration profile')
        else:
            require(topo.get('payload_enabled') is False,'Use the four-counter profile')
        for dev in topo['devices'].values():
            metadata[(topo['host'],dev['bdf'])]=dev['firmware']
    baselines={}
    for r in links:
        if r['label'].startswith('idle-'):
            for side in ('in','out'):
                baselines[r['host'],r['gpu'],r['label'].split('-')[1],side]=r[side+'_raw_Gcount_s']*1e9
    rows=[]
    for r in links:
        if r['label'].startswith('idle-'):
            continue
        direction,n,count,rep=r['label'].split('-')
        side={'I':'in','O':'out'}[direction]
        n,count=int(n),int(count)
        raw=r[side+'_raw_delta']
        require(n in sizes and count==min(65536,268435456//n) and raw and raw>0, r)
        idle=baselines[r['host'],r['gpu'],rep,side]*r['duration_s']
        observed=(raw-idle)/count
        expected=n/4+4*((n+255)//256)
        rows.append(dict(host=r['host'],gpu=r['gpu'],bdf=r['bdf'],firmware=metadata[r['host'],r['bdf']],
                         cycle=r['cycle'],direction=side,rep=int(rep),size=n,messages=count,raw=raw,
                         background_counts=idle,counts_per_message=observed,expected=expected,
                         error_pct=100*(observed/expected-1)))
    keys={(r['host'],r['gpu'],r['direction'],r['rep'],r['size']) for r in rows}
    require(len(keys)==len(rows)==16*2*3*len(sizes),'Repeated calibration cells')
    table(folder/'transfer-results.csv',rows)
    return rows,metadata,health

def p90(a):
    return quantiles(a,n=10,method='inclusive')[8]

def fit(rows,side):
    short={n:median(r['counts_per_message'] for r in rows if r['direction']==side and r['size']==n)
           for n in FIT if n<=256}
    slope=median((short[j]-short[i])/(j-i) for i,j in combinations(short,2))
    intercept=median(y-slope*x for x,y in short.items())
    return 1/slope,intercept/slope

def run(training,validation):
    rows,devs,q1=observations(training,FIT)
    check,test_devs,q2=observations(validation,CHECK)
    require(devs==test_devs and len(devs)==8,'Calibration topology mismatch')
    fitted={s:fit(rows,s) for s in ('in','out')}
    table_rows=[]
    for tag,data,sizes in [('fit',rows,FIT),('holdout',check,CHECK)]:
        for n in sizes:
            for side in ('in','out'):
                sub=[r for r in data if r['size']==n and r['direction']==side]
                errors=[abs(r['error_pct']) for r in sub]
                table_rows.append(dict(group=tag,bytes=n,direction=side,tests=len(sub),
                    median_counts=median(r['counts_per_message'] for r in sub),expected_counts=sub[0]['expected'],
                    abs_error_median_pct=median(errors),abs_error_p90_pct=p90(errors),abs_error_max_pct=max(errors)))
    table(validation/'by-size.csv',table_rows)
    slopes=[]
    for host in sorted(set(r['host'] for r in rows)):
        for gpu in range(8):
            for side in ('in','out'):
                subset=[r for r in rows if r['gpu']==gpu and r['host']==host]
                scale,header=fit(subset,side)
                slopes.append(dict(host=host,gpu=gpu,direction=side,bytes_per_count=scale,overhead_B=header))
    table(validation/'per-gpu.csv',slopes)
    extremes=[r['bytes_per_count'] for r in slopes]
    big=[abs(r['error_pct']) for r in check if r['size']>104]
    small=[abs(r['error_pct']) for r in check if r['size']==104]
    require(all(abs(4-scale)<0.06 and abs(16-header)<1 for scale,header in fitted.values())
            and min(extremes)>3.8 and max(extremes)<4.2 and max(big)<1 and median(small)<2,
            'Conversion not validated. Inspect per-gpu and by-size CSVs.')
    config=dict(bytes_per_count=4,devices=[dict(host=h,bdf=b,firmware=v) for (h,b),v in sorted(devs.items())])
    out=Path(__file__).resolve().parents[1]/'config'
    (out/'raplab.json').write_text(json.dumps(config,indent=2)+'\n')
    lines=['# Raplab PCIe total counter calibration','',
           '**Use four bytes per count for both PCIe totals** on the eight tested CX8s with firmware 40.46.5020. This estimates traffic including transaction overhead. It cannot determine payload alone. Network ports already count bytes.','',
           '## Procedure','',
           'One self-connected RoCE queue pair per GPU used its local CX8 to transfer data between registered GPU and host buffers. The probe checked the round trip before sampling. All 16 GPUs ran in parallel. Each test used the same aligned addresses, one signaled write at a time, and a completion check for every message. No changes were made to firmware or PCIe settings.','',
           'Each of three rounds began with 500 ms idle. Subtract the idle counter rate for that link and direction multiplied by the observed capture duration, then divide by the successful message count. Only the direction carrying the data enters the fit. Production rates retain background traffic.','',
           'Use the six sizes from 64 to 256 bytes to estimate the slope from pairwise differences of the medians. The reciprocal gives bytes per count. Use the median residual to estimate the fixed overhead. Check larger sizes against the resulting model. The five independent sizes include the 104 B route vector with 26 experts, 5,296 B W4A8 dispatch row and 10,240 B BF16 combine row. These are controlled transfers with matching sizes, outside the inference server.','',
           '| Direction | Fitted bytes/count | Fitted overhead per short transfer |',
           '|---|---:|---:|']
    for side,name in [('in','GPU → CX8'),('out','CX8 → GPU')]:
        factor,h=fitted[side]
        lines.append(f'| {name} | {factor:.5f} | {h:.2f} B |')
    lines+=['',f'The 32 separate GPU-direction fits ranged from {min(extremes):.4f} to {max(extremes):.4f} bytes/count. Across both runs, {len(q1+q2)} captures returned {sum(x["samples"] for x in q1+q2):,} samples with zero sequence gaps or skipped reads.','',
            'For these aligned transfers, the fitted total is approximately S + 16 × ceil(S / 256) bytes for S bytes of payload. This is an empirical model for these transactions. Packetization, alignment and read requests can change overhead. Use measured totals directly for mixed traffic. Do not add 16 extra bytes a second time.','',
            '## Formula for each link and direction','',
            'Compute the 32-bit modular delta for each valid pair of samples. Sum these deltas before dividing by total elapsed device time.','',
            '`PCIe total GB/s = 4 × sum(count deltas) / sum(elapsed ns)`','',
            '## Independent validation','',
            'Each row contains 48 measurements across 16 GPUs. Error is the absolute deviation from the predicted total, including overhead.','',
            '| Size (B) | Direction | Expected counts | Median counts | Median error | P90 error | Max error |',
            '|---:|---|---:|---:|---:|---:|---:|']
    for r in table_rows:
        if r['group']=='holdout':
            lines.append('| {bytes:,} | {direction} | {expected_counts:,.0f} | {median_counts:,.3f} | {abs_error_median_pct:.3f}% | {abs_error_p90_pct:.3f}% | {abs_error_max_pct:.3f}% |'.format(**r))
    lines+=['',f'The largest observed error on 5,296 B and larger validation messages was {max(big):.3f}%. At 104 B it was {max(small):.2f}%. Background traffic is proportionally more important at small sizes. These checks do not bound the error of arbitrary application traffic.','',
            'The [DOCA counter definitions](https://networking-docs.nvidia.com/doca/archive/3-6-1/doca-telemetry-diag) describe the directions and payload distinction. The four-byte multiplier is a local measurement. Recheck after firmware or hardware changes.','']
    (validation/'CALIBRATION.md').write_text('\n'.join(lines))
    print('\n'.join(lines[8:]))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('training',type=Path)
    a.add_argument('validation',type=Path)
    args=a.parse_args()
    run(args.training,args.validation)
