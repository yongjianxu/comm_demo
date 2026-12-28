"""Host-local control process. Reads commands on a private pipe or SSH stdin."""
from pathlib import Path
import json, os, re, select, signal, socket, subprocess as sp, sys, time

BUILD = Path(__file__).resolve().parents[1] / 'build'
COUNTER_TYPES = ['pcie_link_inbound_bytes', 'pcie_link_outbound_bytes',
                 'port_rx_bytes', 'port_tx_bytes']

def topology():
    devices = {}
    gpus = {}
    for line in sp.check_output(['nvidia-smi','--query-gpu=index,pci.bus_id','--format=csv,noheader'],text=True).splitlines():
        idx, bdf = line.split(',')
        gpu = (Path('/sys/bus/pci/devices') / bdf.strip().lower()[-12:]).resolve(strict=True)
        gpus[gpu.parent.name] = dict(gpu=int(idx),endpoint=gpu.name)
    for pf in sorted(Path('/sys/class/infiniband').glob('mlx5_[0-7]')):
        dev = (pf/'device').resolve(strict=True)
        if not dev.name.endswith('.0'):
            continue
        links = []
        raw = sp.check_output(['mlxlink','-d',pf.name,'--port_type','PCIE','--show_links'],text=True,timeout=20)
        for line in raw.splitlines():
            line = re.sub(r'\x1b\[[0-9;]*m','',line)
            m = re.match(r'\s*Link\s+\d+\s*:\s*(.*)',line)
            if not m:
                continue
            a = [v.strip() for v in m[1].split(',')]
            bridge = a[4].lower()
            if bridge.count(':') == 1:
                bridge = '0000:'+bridge
            if bridge in gpus:
                d,p,n = map(int,a[:3])
                links.append(dict(**gpus[bridge],bridge=bridge,dpn=(d<<16)|(p<<8)|n))
        if len(links)!=2 or len({l['dpn'] for l in links})!=2:
            raise RuntimeError((pf,raw,gpus))
        devices[pf.name] = dict(bdf=dev.name, firmware=(pf/'fw_ver').read_text().strip(),links=links)
    if sorted(l['gpu'] for d in devices.values() for l in d['links'])!=list(range(8)):
        raise RuntimeError(devices)
    return dict(host=socket.gethostname(),devices=devices)

def receive(p,expected,timeout=45):
    if not select.select([p.stdout],[],[],timeout)[0]:
        raise TimeoutError((p.args,expected))
    fields = p.stdout.readline().strip().split()
    if not fields or fields[0]!=expected:
        raise RuntimeError((p.args,expected,fields,p.poll()))
    return list(map(int,fields[1:]))

def main(directory):
    directory.mkdir(mode=0o700,parents=True,exist_ok=False)
    topo=topology()
    topo["counter_types"]=COUNTER_TYPES
    (directory/'topology.json').write_text(json.dumps(topo,indent=2))
    procs={}
    try:
        for pf,d in topo['devices'].items():
            folder=directory/pf
            folder.mkdir()
            args=[str(BUILD/'collector'),d['bdf'],*[str(l['dpn']) for l in d['links']]]
            procs[pf]=sp.Popen(args,cwd=folder,stdin=sp.DEVNULL,stdout=sp.PIPE,text=True)
        for p in procs.values():
            receive(p,'IDLE')
        print('IDLE',flush=True)
        running=False
        cycle=0
        for cmd in sys.stdin:
            cmd=cmd.strip()
            if cmd=='QUIT':
                break
            if cmd=='SYNC' and not running:
                print('SYNC',time.monotonic_ns(),flush=True)
                continue
            if cmd!=('STOP' if running else 'START'):
                raise ValueError(cmd)
            if not running:
                cycle+=1
            ack='DONE' if running else 'READY'
            for p in procs.values():
                p.send_signal(signal.SIGUSR2 if running else signal.SIGUSR1)
            results={pf:receive(p,ack) for pf,p in procs.items()}
            if any(r[0]!=cycle for r in results.values()):
                raise ValueError(results)
            with (directory/'events.jsonl').open('a') as f:
                print(json.dumps(dict(event=ack,host_ns=time.time_ns(),results=results)),file=f)
            print(ack,cycle,flush=True)
            running=not running
    finally:
        for p in procs.values():
            p.terminate()
        for p in procs.values():
            try:
                p.wait(10)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
        if any(p.returncode for p in procs.values()):
            raise RuntimeError('collector exited abnormally')

if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)!=2:
        raise SystemExit("usage: agent.py OUTPUT_DIR")
    main(Path(sys.argv[1]))
