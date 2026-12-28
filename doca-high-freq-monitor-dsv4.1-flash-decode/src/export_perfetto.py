"""Offline native Perfetto export for the two-host Raplab monitor."""
import argparse
import csv
import heapq
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from report import audit, diffs, jsonl, read_trace, require, table, total_factor, unwrap_total

DEPS = Path(__file__).resolve().parents[1] / '.perfetto-deps'
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))
from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb

NODES = ('head', 'worker')


def align(path, cols, ready, pf, node, commands):
    """Map a device's first sample to a common, approximate time base."""
    _, period, started = ready[pf]
    ids, rtc, skew = cols[:3]
    start, stop = commands
    if 'worker_clock' not in start and 'worker_clock' not in stop:
        # Older recordings give no measurement of the difference between host clocks.
        return dict(method='relative start', first_ns=started-min(v[2] for v in ready.values()),
                    anchors=0, half_width_ns=None, host_half_rtt_ns=None,
                    host_offset_change_ns=None, bracket_gap_ns=None)
    sync = [c['worker_clock'] for c in commands]
    offset = (sync[0]['offset_ns']+sync[1]['offset_ns'])//2 if node=='worker' else 0
    half_rtt = max(s['rtt_ns'] for s in sync)//2 if node=='worker' else 0
    change = abs(sync[0]['offset_ns']-sync[1]['offset_ns']) if node=='worker' else 0
    # For the most recent completed sample, allow one period of phase
    # plus acquisition skew and the entire query window. Keep the RTC scale.
    windows = []
    with path.with_suffix('.anchors').open() as f:
        last = -1
        for row in csv.DictReader(f):
            i, a, b = (int(row[k]) for k in ('sample_id','query_begin_ns','query_end_ns'))
            require(last < i < len(ids) and ids[i]==i and started<=a<=b, f'Bad anchor at {path}')
            last = i
            elapsed = rtc[i]-rtc[0]
            windows.append((a-period-skew[i]-elapsed, b-elapsed))
    require(windows and last==len(ids)-1, f'Missing anchor at {path}')
    lo, hi = max(w[0] for w in windows), min(w[1] for w in windows)
    # A gap indicates drift or a violated availability assumption. Show it explicitly.
    return dict(method='software estimate', first_ns=(lo+hi)//2+offset, anchors=len(windows),
                half_width_ns=(hi-lo)//2 if hi>=lo else None, host_half_rtt_ns=half_rtt,
                host_offset_change_ns=change, bracket_gap_ns=max(0,lo-hi))


def streams(data, cycle, commands, quality):
    adapters = []
    for node_idx, node in enumerate(NODES):
        base = data/node
        topo = json.loads((base/'topology.json').read_text())
        ready = jsonl(base/'events.jsonl')[2*cycle-2]['results']
        for pf, dev in sorted(topo['devices'].items()):
            path = base/pf/f'{cycle:04d}.csv'
            health = quality[node,pf]
            require(health['status']=='ok', f'{path}: {health["status"]}')
            factor = total_factor(topo['host'], dev)
            require(factor, f'{path}: no PCIe calibration for this adapter and firmware')
            cols = read_trace(path)
            ids, rtc, skew = cols[:3]
            dt = diffs(rtc)
            require(len(ids)==int(health['samples']) and ids==tuple(range(len(ids)))
                    and min(dt)>0, f'{path}: inconsistent samples')
            clock = align(path,cols,ready,pf,node,commands)
            clock.update(node=node,host=topo['host'],pf=pf,max_skew_ns=max(skew),
                         start_ack_ns=commands[0]['ack_ns']-commands[0]['request_ns'])
            tracks = []
            for j, link in enumerate(dev['links']):
                gpu = link['gpu']
                rank = gpu+8*node_idx
                for k, direction in enumerate(('TX','RX')):
                    series = unwrap_total(cols[3+4*j+k],dt)
                    require(series is not None, f'{path}: invalid GPU counter')
                    tracks.append((f'{node} R{rank:02d} GPU{gpu} PCIe {direction}', series, factor))
            for j in range(2):
                for k, direction in enumerate(('RX','TX')):
                    series = cols[11+2*j+k]
                    require(min(diffs(series))>=0, f'{path}: invalid port counter')
                    tracks.append((f'{node} {pf} port {j} NIC {direction}', series, 1))
            adapters.append((clock,rtc,tracks))
    require(len(adapters)==8 and len({t[0] for _,_,ts in adapters for t in ts})==64,
            'Expected 16 GPUs and 16 network ports')
    origin = min(c['first_ns'] for c,_,_ in adapters)
    for clock, rtc, _ in adapters:
        clock['start_ns'] = clock.pop('first_ns')-origin
        clock['end_ns'] = clock['start_ns']+rtc[-1]-rtc[0]
    return adapters


def descriptor(batch, uuid, name, parent=0, counter=False):
    d = batch.packet.add(trusted_packet_sequence_id=1).track_descriptor
    d.uuid, d.name = uuid, name
    if parent:
        d.parent_uuid = parent
    if counter:
        d.counter.unit_name = 'GB/s'


def intervals(index, clock, rtc):
    base = clock['start_ns']-rtc[0]
    for i, stamp in enumerate(rtc):
        yield stamp+base, index, i


def write_trace(out, adapters):
    batch = pb.Trace()
    for idx,node in enumerate(NODES):
        host = next(c['host'] for c,_,_ in adapters if c['node']==node)
        descriptor(batch,idx+1, f'{node} | {host}')
    sources, info = [], []
    for idx,(clock,rtc,tracks) in enumerate(adapters):
        parent = 10+idx
        descriptor(batch,parent,clock['node']+' '+clock['pf'],1+NODES.index(clock['node']))
        sources.append(intervals(idx,clock,rtc))
        for j,(name,col,factor) in enumerate(tracks):
            descriptor(batch,100+8*idx+j,name+' (GB/s)',parent,True)
            info.append(dict(name=name+' (GB/s)',pf=clock['pf'],node=clock['node'],
                             intervals=len(rtc)-1,start_ns=clock['start_ns'],end_ns=clock['end_ns'],
                             mean_GB_s=(col[-1]-col[0])*factor/(rtc[-1]-rtc[0])))
    for stamp,idx,i in heapq.merge(*sources):
        clock,rtc,tracks = adapters[idx]
        if i==0 or i==len(rtc)-1:
            event = batch.packet.add(timestamp=stamp,trusted_packet_sequence_id=1).track_event
            event.track_uuid = 10+idx
            if i==0:
                event.type = pb.TrackEvent.TYPE_SLICE_BEGIN
                event.name = f'Capture | {clock["method"]} | approximate alignment'
            else:
                event.type = pb.TrackEvent.TYPE_SLICE_END
                continue
        dt = rtc[i+1]-rtc[i]
        for j,(_,col,factor) in enumerate(tracks):
            event = batch.packet.add(timestamp=stamp,trusted_packet_sequence_id=1).track_event
            event.type = pb.TrackEvent.TYPE_COUNTER
            event.track_uuid = 100+8*idx+j
            event.double_counter_value = (col[i+1]-col[i])*factor/dt
        if len(batch.packet)>=8192:
            out.write(batch.SerializeToString())
            batch.Clear()
    out.write(batch.SerializeToString())
    return info


def export(folder, health=None):
    folder = Path(folder)
    data = folder/'telemetry' if (folder/'telemetry').is_dir() else folder
    if health is None:
        health = audit(data)[0]
    require(all(q['status']=='ok' for q in health),'Perfetto requires complete, healthy captures')
    events = jsonl(data/'replays.jsonl')
    output = folder/'perfetto'
    output.mkdir(mode=0o700,exist_ok=True)
    clocks, manifest = [], []
    lines = ['# EP16 bandwidth traces','',
             'Open a local .pftrace file in [Perfetto](https://ui.perfetto.dev). Expand each host and CX8 to inspect its GPU and network tracks.','',
             '| Replay | Tracks | Rate observations | Clock alignment |',
             '|---|---:|---:|---|']
    for i in range(0,len(events),2):
        commands = events[i:i+2]
        cycle, label = commands[0]['cycle'],commands[0]['label']
        slug = re.sub('[^A-Za-z0-9_-]+','-',label)[:96]
        file = output/f'{cycle:04d}-{slug}.pftrace'
        quality = {(q['node'],q['pf']):q for q in health if int(q['cycle'])==cycle}
        adapters = streams(data,cycle,commands,quality)
        with tempfile.NamedTemporaryFile(dir=output,delete=False) as tmp:
            try:
                info = write_trace(tmp,adapters)
                tmp.close()
                os.replace(tmp.name,file)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        count = sum(t['intervals'] for t in info)
        method = adapters[0][0]['method']
        for c,_,_ in adapters:
            clocks.append(dict(file=file.name,**c))
        lines.append(f'| [{file.name}]({file.name}) | {len(info)} | {count:,} | {method} |')
        manifest.append(dict(file=file.name,label=label,cycle=cycle,alignment=method,tracks=info))
        print(file, count, 'counter observations',flush=True)
        del adapters
    lines += ['', 'Rates are in decimal GB/s over consecutive device samples. PCIe TX and RX use the GPU perspective. NIC tracks describe physical ports. Rank labels assume the standard EP16 launch order.',
              '', 'Each CX8 capture slice marks its valid time range. Archive traces use relative starts per host. New traces use software clock estimates. Cross-device timing is approximate. Do not infer sub-millisecond ordering or decode-step boundaries.',
              '', '[Clock diagnostics](alignment.csv) · [Track metadata](manifest.json)']
    table(output/'alignment.csv', clocks)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'index.md').write_text('\n'.join(lines)+'\n')
    return manifest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    export(parser.parse_args().folder)
