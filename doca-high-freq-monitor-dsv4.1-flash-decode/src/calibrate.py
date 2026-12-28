"""Run local GPUDirect transfers on both nodes, with the default Diag profile."""
import argparse, json, os, subprocess as sp, sys, time
from pathlib import Path
from agent import receive
from monitor import Monitor, SRC, BUILD, SSH

def drive(directory):
    info=json.loads((directory/'topology.json').read_text())
    procs=[]
    try:
        for pf,dev in info['devices'].items():
            for link in dev['links']:
                index=link['dpn']&255
                nic='mlx5_'+str(int(pf.split('_')[1])+index)
                if (Path('/sys/class/infiniband')/nic/'device').resolve().name!=dev['bdf'][:-1]+str(index):
                    raise RuntimeError('Wrong GPU-local NIC selection')
                procs.append(sp.Popen([str(BUILD/'probe'),nic,link['endpoint']],stdin=sp.PIPE,stdout=sp.PIPE,text=True))
        for p in procs:
            receive(p,'READY')
        print('READY',len(procs),flush=True)
        for cmd in sys.stdin:
            d,n,r=cmd.split()
            for p in procs:
                print(cmd.strip(),file=p.stdin,flush=True)
            for p in procs:
                if receive(p,'DONE')!=[int(n),int(r)]:
                    raise RuntimeError('Mismatched completion')
            print('DONE',len(procs),flush=True)
    finally:
        for p in procs:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
        for p in procs:
            try:
                p.wait(10)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
        if any(p.returncode for p in procs):
            raise RuntimeError('Probe failed')

def run(folder,holdout=False):
    for dest in ([],SSH):
        used=sp.check_output(dest+['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if len(used.splitlines())!=8 or max(map(int,used.splitlines()))>256:
            raise RuntimeError('GPUs busy')
    with Monitor(folder) as monitor:
        remote=monitor.remote
        monitor.stage(BUILD/'probe',SRC/'calibrate.py',SRC/'monitor.py')
        hosts=[]
        try:
            for cmd in ([sys.executable,str(SRC/'calibrate.py'),'--agent',str(folder/'head')],
                        SSH+['cd '+remote+' && exec python3 src/calibrate.py --agent worker']):
                hosts.append(sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE,text=True))
            for p in hosts:
                if receive(p,'READY',90)!=[8]:
                    raise RuntimeError('Need eight verified GPU paths')
            sizes=[64,96,128,160,192,256,384,512,1024,4096,5120,65536,1048576]
            if holdout:
                # EP16 static +32 count, W4A8 dispatch rows and BF16 combine rows.
                sizes=[104,5296,10240,9*5296,8*10240]
            (folder/'sizes.json').write_text(json.dumps(dict(sizes=sizes,holdout=holdout)))
            for rep in (1,2,3):
                monitor.command(f'idle-{rep}')
                time.sleep(.5)
                monitor.command(None)
                for size in (sizes if rep!=2 else sizes[::-1]):
                    count=min(65536,268435456//size)
                    for d in ('IO' if rep!=2 else 'OI'):
                        label=f'{d}-{size}-{count}-{rep}'
                        monitor.command(label)
                        try:
                            time.sleep(.012)
                            for host in hosts:
                                print(d,size,count,file=host.stdin,flush=True)
                            for host in hosts:
                                if receive(host,'DONE',60)!=[8]:
                                    raise RuntimeError('Not all GPUs completed')
                            time.sleep(.012)
                        finally:
                            monitor.command(None)
                        print(monitor.count,label,flush=True)
        finally:
            for p in hosts:
                p.stdin.close()
            for p in hosts:
                p.wait(timeout=30)
            if any(p.returncode for p in hosts):
                raise RuntimeError('Host calibration agent failed')

if __name__=='__main__':
    os.umask(0o077)
    args=argparse.ArgumentParser()
    args.add_argument('folder',type=Path)
    args.add_argument('--agent',action='store_true')
    args.add_argument('--holdout',action='store_true')
    a=args.parse_args()
    if a.agent:
        drive(a.folder)
    else:
        run(a.folder.resolve(),a.holdout)
