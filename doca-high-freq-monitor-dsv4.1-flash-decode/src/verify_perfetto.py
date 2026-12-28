"""Import the native tracks locally and compare every weighted average to report.py."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
from report import require, table

SQL = """
WITH samples AS (
  SELECT track_id, ts, value, LEAD(ts) OVER (PARTITION BY track_id ORDER BY ts) AS next_ts
  FROM counter
), intervals AS (
  SELECT t.name, t.unit, s.ts, s.value, coalesce(s.next_ts, a.ts + a.dur) - s.ts AS dt
  FROM samples s JOIN counter_track t ON t.id=s.track_id
  JOIN slice a ON t.parent_id=a.track_id
)
SELECT name,unit,count(*) AS n,min(dt) AS min_dt,min(value) AS min_value,sum(dt) AS duration,
       printf('%.16g',sum(value*dt)/sum(dt)) AS avg_rate,
       (SELECT count(*) FROM stats WHERE severity IN ('error','data_loss') AND value>0) AS errors,
       (SELECT count(*) FROM counter_track) AS tracks
FROM intervals GROUP BY name,unit;
"""


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(folder, shell):
    data = folder/'telemetry' if (folder/'telemetry').is_dir() else folder
    out = folder/'perfetto'
    results = []
    for replay in json.loads((out/'manifest.json').read_text()):
        file, cycle = out/replay['file'], str(replay['cycle'])
        expected = {}
        counts = {(q['node'],q['pf']):int(q['samples'])-1 for q in rows(data/'quality.csv') if q['cycle']==cycle}
        for kind in ('gpu-links','network-ports'):
            for r in rows(data/(kind+'.csv')):
                if r['cycle']!=cycle:
                    continue
                node, pf = r['node'], r['pf']
                if kind=='gpu-links':
                    gpu = int(r['gpu'])
                    rank = gpu + (8 if node=='worker' else 0)
                    key = f'{node} R{rank:02d} GPU{gpu} PCIe'
                    fields = [('TX','in_total_GB_s'),('RX','out_total_GB_s')]
                else:
                    key = f'{node} {pf} port {r["local_port"]} NIC'
                    fields = [('TX','tx_GB_s'),('RX','rx_GB_s')]
                for direction,field in fields:
                    expected[f'{key} {direction} (GB/s)'] = (counts[node,pf],float(r[field]),round(float(r['duration_s'])*1e9))
        raw = subprocess.check_output([str(shell),'query','--format','csv',str(file),SQL],text=True)
        actual = list(csv.DictReader(io.StringIO(raw)))
        require(len(expected)==len(actual)==64 and {r['name'] for r in actual}==set(expected), file)
        errors = []
        for r in actual:
            intervals,rate,span = expected[r['name']]
            require(int(r['tracks'])==64 and int(r['errors'])==0 and r['unit']=='GB/s',r)
            require(int(r['n'])==intervals and int(r['min_dt'])>0 and float(r['min_value'])>=0,r)
            require(int(r['duration'])==span and math.isclose(rate,float(r['avg_rate']),rel_tol=1e-9,abs_tol=1e-12),r)
            errors.append(abs(rate-float(r['avg_rate'])))
        result = dict(file=file.name,tracks=len(actual),observations=sum(int(r['n']) for r in actual),
                      max_abs_mean_error_GB_s=max(errors),status='ok')
        print(result,flush=True)
        results.append(result)
    table(out/'verified.csv',results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('trace_processor_shell',type=Path)
    args = parser.parse_args()
    check(args.folder,args.trace_processor_shell.resolve())
