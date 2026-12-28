"""Audit captures independently of server timings. Optionally compare matched EP16 arms."""
import argparse, csv, json, statistics as stats, sys
from pathlib import Path
from agent import COUNTER_TYPES

def total_factor(host,device):
    config=Path(__file__).resolve().parents[1]/'config'/'raplab.json'
    if not config.is_file():
        return None
    profile=json.loads(config.read_text())
    key=dict(host=host,bdf=device['bdf'],firmware=device.get('firmware'))
    return profile['bytes_per_count'] if key in profile['devices'] else None

def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def require(condition,message):
    if not condition:
        raise ValueError(message)

def read_trace(path):
    with path.open() as f:
        rows=csv.reader(f)
        header=next(rows)
        expected=['sample_id','start_rtc_ns','skew_ns']
        for link in (0,1):
            expected += [f'link{link}_pcie_link_{direction}_bytes' for direction in
                         ('inbound','outbound','inbound_data','outbound_data')]
        expected += ['port0_rx_bytes','port0_tx_bytes','port1_rx_bytes','port1_tx_bytes']
        reduced=[h for h in expected if not h.endswith('_data_bytes')]
        require(header in (expected,reduced), f'{path}: unknown format')
        values=[]
        for row in rows:
            require(len(row)==len(header), f'{path}: truncated row')
            values.append(tuple(map(int,row)))
    require(len(values)>1, f'{path}: insufficient samples')
    # Keep the legacy tuple positions for older captures. Absent series stay absent.
    columns=dict(zip(header,zip(*values)))
    return [columns.get(h) for h in expected]

def diffs(col):
    return [b-a for a,b in zip(col,col[1:])]

def unwrap_total(col,dt,bits=32):
    # Totals 01/02 cross 2^32, inbound payload 03 crosses 2^39 on Raplab.
    # Never infer width from a single discontinuity.
    if bits not in (32,39) or len(col)!=len(dt)+1:
        return None
    # Accept near-boundary crossings only on a continuous 1 ms trace.
    if min(col)<0 or max(col)>=2**bits:
        return None
    values=[col[0]]
    for i,(a,b) in enumerate(zip(col,col[1:])):
        delta=(b-a) & ((1<<bits)-1)
        if not (0 < dt[i] <= 1500000) or delta > 2**26:
            return None
        values.append(values[-1]+delta)
    return values

def rates(counter,dt):
    delta=diffs(counter)
    # Counter width or reset semantics may vary across firmware. Never guess a wrap.
    if min(delta)<0 or min(dt)<=0:
        return None,None,'decrease_or_bad_clock'
    if max(delta)==0:
        return 0.0,0.0,'flat'
    return sum(delta)/sum(dt),stats.quantiles([v/t for v,t in zip(delta,dt)],n=10,method='inclusive')[8] if len(dt)>1 else delta[0]/dt[0],'active'

def audit(path):
    events=jsonl(path/'replays.jsonl')
    require(len(events)>0 and len(events)%2==0,'unpaired start/stop')
    runs={}
    for i in range(0,len(events),2):
        a,b=events[i:i+2]
        k=i//2+1
        require(a['action']=='START' and b['action']=='STOP' and a['cycle']==b['cycle']==k
                and a['label']==b['label'] and a['request_ns']<=a['ack_ns']<b['request_ns']<=b['ack_ns'],(a,b))
        runs[k]=(a,b)
    health=[]; links=[]; ports=[]
    legacy=None
    for node in ('head','worker'):
        root=path/node
        topo=json.loads((root/'topology.json').read_text())
        devices=topo['devices']
        require(sorted(l['gpu'] for d in devices.values() for l in d['links'])==list(range(8)),topo)
        log=jsonl(root/'events.jsonl')
        require(len(log)==len(events) and len(devices)==4, root)
        for pf,d in devices.items():
            factor=total_factor(topo['host'],d)
            files=sorted((root/pf).glob('*.csv'))
            require(len(files)==len(runs),f'{pf}: wrong file count')
            for k,(a,b) in runs.items():
                start,stop=log[2*k-2:2*k]
                require((start['event'],stop['event'])==('READY','DONE'),pf)
                idx,period,t0=start['results'][pf]
                end,rows,skipped,polls,t1=stop['results'][pf]
                require(idx==end==k,pf)
                file=root/pf/f'{k:04}.csv'
                cols=read_trace(file)
                if legacy is None:
                    legacy=cols[5] is not None
                require(legacy==(cols[5] is not None),f'{file}: mixed capture formats')
                if 'counter_types' in topo:
                    require(topo['counter_types']==COUNTER_TYPES and not legacy,
                            f'{file}: columns disagree with topology counter types')
                ids,t,skew=cols[:3]
                dt=diffs(t)
                gaps=sum((x & 0xffffffff)!=1 for x in diffs(ids))
                sample_ns=stats.mean(dt)
                span=t[-1]-t[0]
                flags=[]
                if skipped or gaps or ids[0]!=0:
                    flags.append('sequence')
                if len(t)!=rows:
                    flags.append('count')
                if min(dt)<=0 or max(dt)>1.5*period or abs(sample_ns/1e6-1)>.01:
                    flags.append('period')
                if abs(t1-t0-span)>max(5e6,0.005*span) or span+3e6<b['request_ns']-a['ack_ns']:
                    flags.append('coverage')
                key=dict(label=a['label'],cycle=k,node=node,host=topo['host'],pf=pf,bdf=d['bdf'])
                health.append(dict(**key,samples=len(t),polls=polls,skipped_reads=skipped,sequence_errors=gaps,
                    duration_s=span/1e9,mean_ms=sample_ns/1e6,min_ms=min(dt)/1e6,max_ms=max(dt)/1e6,
                    max_skew_us=max(skew)/1000,start_ack_ms=(a['ack_ns']-a['request_ns'])/1e6,
                    stop_ack_ms=(b['ack_ns']-b['request_ns'])/1e6,status=','.join(flags) or 'ok'))
                for j,l in enumerate(d['links']):
                    r=dict(**key,bytes_per_count=factor,gpu=l['gpu'],endpoint=l['endpoint'],dpn=hex(l['dpn']),duration_s=span/1e9)
                    for off,side in enumerate(('in','out')):
                        raw=cols[3+j*4+off]
                        r[side+'_raw_decreases']=sum(x<0 for x in diffs(raw))
                        adjusted=unwrap_total(raw,dt) if not flags else None
                        r[side+'_raw_delta']=adjusted[-1]-adjusted[0] if adjusted else None
                        r[side+'_raw_Gcount_s']=r[side+'_raw_delta']/span if adjusted else None
                        r[side+'_total_GB_s']=factor*r[side+'_raw_Gcount_s'] if factor and adjusted else None
                        r[side+'_total_p90_GB_s']=factor*rates(adjusted,dt)[1] if factor and adjusted else None
                        payload=cols[5+j*4+off]
                        if payload is None:
                            continue
                        r[side+'_payload_decreases']=sum(x<0 for x in diffs(payload))
                        if side=='in' and r[side+'_payload_decreases'] and not flags:
                            payload=unwrap_total(payload,dt,39)
                        mean,p90,status=rates(payload,dt) if payload else (None,None,'invalid_discontinuity')
                        if status=='flat':
                            mean=p90=None
                            status='flat_unverified'
                        r[side+'_payload_GB_s']=mean
                        r[side+'_p90_GB_s']=p90
                        r[side+'_status']=status
                    links.append(r)
                for port in (0,1):
                    r=dict(**key,local_port=port,duration_s=span/1e9)
                    for off,side in enumerate(('rx','tx')):
                        mean,p90,status=rates(cols[11+2*port+off],dt) if not flags else (None,None,'capture_flagged')
                        r[side+'_GB_s']=mean
                        r[side+'_p90_GB_s']=p90
                        r[side+'_status']=status
                    ports.append(r)
    table(path/'quality.csv',health)
    table(path/'gpu-links.csv',links)
    table(path/'network-ports.csv',ports)
    return health,links,ports

def benchmark(root):
    sys.path.insert(0,str(root))
    from validate import validate
    from measure import measure,pool
    folder=root/'resume-id6/ep16/w4a8'
    with (folder/'sweep-status.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    expected={(c,i) for c in (16,64,512) for i in range(1,5)}
    require(len(rows)==12 and {(int(r['concurrency']),int(r['replay'])) for r in rows if r['status']=='valid'}==expected,'Incomplete benchmark')
    events=jsonl(root/'telemetry/replays.jsonl')
    stamps={v['label']:v for v in events if v['action']=='START'}
    ends={v['label']:v for v in events if v['action']=='STOP'}
    require(len(stamps)==len(ends)==6,'Expected six monitored replays')
    points=[]; comparison=[]
    for c in (16,64,512):
        arms={'off':[],'on':[]}
        for i in range(1,5):
            label=f'8192-c{c}-r{i}'
            mode='on' if i in (2,3) else 'off'
            require((label in stamps)==(mode=='on'),label)
            obj,durations=validate(folder/'points'/(label+'.json'),c,8192,16)
            x,y=obj['replay_client_unix_ns']
            require(x<y,label)
            if mode=='on':
                require(stamps[label]['ack_ns']<=x<y<=ends[label]['request_ns'],label)
            else:
                require(all(y<=v['request_ns'] or x>=ends[k]['ack_ns'] for k,v in stamps.items()),label)
            data=measure(obj,durations)
            arms[mode].append(data)
            points.append(dict(C=c,replay=i,monitor=mode,replay_s=(y-x)/1e9,**pool([data],c,16)))
        off,on=(pool(arms[m],c,16) for m in ('off','on'))
        r={'C':c}
        for field in ['avg_ms','p90_ms','accepted_pct','tok_s_GPU','total_tok_s','avg_TPS','p90_TPS']:
            r['off_'+field]=off[field]
            r['on_'+field]=on[field]
            r['change_pct_'+field]=100*(on[field]/off[field]-1) if off[field] else None
        comparison.append(r)
    table(root/'replays.csv',points)
    table(root/'comparison.csv',comparison)
    return comparison

def main(folder):
    data=folder/'telemetry' if (folder/'manifest.json').is_file() else folder
    q,l,p=audit(data)
    payload='in_payload_GB_s' in l[0]
    calibrated=all(x['bytes_per_count'] for x in l)
    unit='GB/s' if calibrated else 'Gcount/s'
    kind='_total_GB_s' if calibrated else '_raw_Gcount_s'
    lines=['# DOCA monitor validation','',f'{len(q)} adapter captures, {sum(r["samples"] for r in q):,} samples, '
           f'{sum(r["sequence_errors"] for r in q)} sequence errors, {sum(r["skipped_reads"] for r in q)} skipped reads. '
           f'{sum(r["status"]!="ok" for r in q)} captures flagged.','',
           f'Mean periods range from {min(r["mean_ms"] for r in q):.6f} to {max(r["mean_ms"] for r in q):.6f} ms. '
           f'Maximum timestamp skew within a sample was {max(r["max_skew_us"] for r in q):.1f} µs.','']
    lines+=['## Counter rates','',
            '| Counter | Scope | Unit | Valid captures |',
            '|---|---|---|---:|']
    for name,scope,units,rows,field in (
        (COUNTER_TYPES[0],'GPU → CX8',unit,l,'in'+kind),
        (COUNTER_TYPES[1],'CX8 → GPU',unit,l,'out'+kind),
        (COUNTER_TYPES[2],'Network → CX8','GB/s',p,'rx_GB_s'),
        (COUNTER_TYPES[3],'CX8 → network','GB/s',p,'tx_GB_s')):
        valid=sum(x[field] is not None for x in rows)
        lines.append(f'| `{name}` | {scope} | {units} | {valid}/{len(rows)} |')
    lines+=['','A valid capture can be idle. PCIe totals include transaction overhead.','']
    if folder!=data:
        cmp=benchmark(folder)
        lines += ['## EP16 GPI W4A8 · 8K/1K · two replays per arm','',
                  '| C | Off ms | On ms | Change | Off P90 ms | On P90 ms | Change | Off tok/s/GPU | On tok/s/GPU |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in cmp:
            lines.append('| {C} | {off_avg_ms:.3f} | {on_avg_ms:.3f} | {change_pct_avg_ms:+.2f}% | {off_p90_ms:.3f} | {on_p90_ms:.3f} | {change_pct_p90_ms:+.2f}% | {off_tok_s_GPU:.1f} | {on_tok_s_GPU:.1f} |'.format(**r))
        lines+=['','Positive time changes mean slower measured steps. The order was off, on, on, off. Each replay used 39 intervals. Real routing and acceptance vary. Two matched pairs cannot establish a small causal overhead.','',
                '## Timed acceptance and throughput','',
                '| C | Off acceptance | On acceptance | Off total tok/s | On total tok/s | Off P90 TPS/user | On P90 TPS/user |',
                '|---:|---:|---:|---:|---:|---:|---:|']
        for r in cmp:
            lines.append('| {C} | {off_accepted_pct:.2f}% | {on_accepted_pct:.2f}% | {off_total_tok_s:.1f} | {on_total_tok_s:.1f} | {off_p90_TPS:.1f} | {on_p90_TPS:.1f} |'.format(**r))
        lines+=['','[Per-replay measurements](replays.csv) · [Pooled comparison](comparison.csv) · [Interactive telemetry](timeline.html)','',
                '## Full replay traffic','','[Capture diagnostics](telemetry/quality.csv) · [GPU-facing counters](telemetry/gpu-links.csv) · [Network ports](telemetry/network-ports.csv)','',
                f'| Replay | GPU to CX8 {unit} per GPU | CX8 to GPU {unit} per GPU | Network RX GB/s per port | Network TX GB/s per port |',
                '|---|---:|---:|---:|']
        def metric(rows,label,field):
            values=[v[field] for v in rows if v['label']==label]
            if not values or None in values or any(x['status']!='ok' for x in q if x['label']==label):
                return 'unavailable'
            return f'{stats.mean(values):.3f}'
        for label in dict.fromkeys(x['label'] for x in q):
            lines.append(f"| {label} | {metric(l,label,'in'+kind)} | {metric(l,label,'out'+kind)} | {metric(p,label,'rx_GB_s')} | {metric(p,label,'tx_GB_s')} |")
        lines+=['','Each link rate uses its device timestamps. Each PCIe total averages 16 GPU links and includes transaction overhead. Each network mean covers all 16 physical ports. Capture includes warmup, batch drain and control margins. It is independent of the server timing window.','']
    lines += ['## Counter coverage','']
    if payload:
        lines += ['| Host | GPU | PF0 | Inbound payload | Outbound payload | Inbound total | Outbound total |',
                  '|---|---:|---|---:|---:|---:|---:|']
    else:
        lines += ['| Host | GPU | PF0 | Inbound total | Outbound total |','|---|---:|---|---:|---:|']
    for node in ('head','worker'):
        for g in range(8):
            sub=[x for x in l if x['node']==node and x['gpu']==g]
            counts=[sum(x[side+'_status']=='active' for x in sub) for side in ('in','out')] if payload else []
            counts += [sum((x[side+'_raw_delta'] or 0)>0 for x in sub) for side in ('in','out')]
            lines.append(f"| {node} | {g} | {sub[0]['pf']} | "+' | '.join(f'{v}/{len(sub)}' for v in counts)+' |')
    lines+=['','Coverage counts captures with activity. Totals include transaction overhead and use checked 32-bit rollover correction.',
            'Both directions use the Raplab calibration of four bytes per count.' if calibrated else
            'At least one device lacks calibration. Use raw counts for comparisons.']
    if payload:
        lines+=['',f'Flat outbound payload readings on {sum(x["out_status"]=="flat_unverified" for x in l)}/{len(l)} GPU link captures are treated as unavailable.']
    if calibrated and all(r['status']=='ok' for r in q):
        try:
            from export_perfetto import export
        except ModuleNotFoundError as exc:
            print(f'Skipping Perfetto export ({exc}). See requirements-perfetto.txt.',file=sys.stderr)
        else:
            manifest=export(folder,q)
            lines+=['','## Perfetto bandwidth traces','',
                    f'[Open the index for {len(manifest)} monitored replays](perfetto/index.md) · [Clock diagnostics](perfetto/alignment.csv)',
                    '', 'Each replay has 32 GPU PCIe and 32 physical network counter tracks in GB/s. '
                    'Timing is approximate across adapters. Rank labels assume one rank per GPU in Raplab launch order.']
    lines+=['']
    (folder/'RESULTS.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
    require(all(r['status']=='ok' for r in q),'Capture quality check failed')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder.resolve())
