"""Controller for an EP16 replay. One private SSH stream to the worker."""
from pathlib import Path
import argparse, json, os, signal, socket, subprocess as sp, sys, time, uuid
from agent import receive

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
BUILD=ROOT/'build'
WORKER='10.6.142.6'
SSH=['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=8','-oServerAliveInterval=15','-oServerAliveCountMax=3',WORKER]

class Monitor:
    def __init__(self,path):
        self.path=Path(path).resolve()
        self.path.mkdir(parents=True,mode=0o700,exist_ok=False)
        self.remote='/tmp/doca-high-freq-monitor-dsv4.1-flash-decode-'+uuid.uuid4().hex[:12]
        self.procs=[]
        self.count=0
        self.current=None
        self.labels=set()
        (self.path/'worker-dir').write_text(self.remote+'\n')

    def stage(self, *files):
        # Mirror the local src/ and build/ directories without copying unrelated files.
        for folder in (SRC, BUILD):
            paths = [str(p) for p in files if p.parent == folder]
            if paths:
                sp.run(['scp','-q','-oBatchMode=yes','-oStrictHostKeyChecking=yes',
                        *paths, f'{WORKER}:{self.remote}/{folder.name}/'],check=True)

    def __enter__(self):
        sp.run(SSH+['mkdir','-m','700',self.remote,self.remote+'/src',self.remote+'/build'],check=True)
        self.stage(BUILD/'collector',SRC/'agent.py')
        try:
            local=['python3',str(SRC/'agent.py'),str(self.path/'head')]
            remote=SSH+['cd '+self.remote+' && exec python3 src/agent.py worker']
            for cmd in (local,remote):
                self.procs.append(sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE,text=True))
            for p in self.procs:
                receive(p,'IDLE',100)
        except BaseException:
            self.close()
            raise
        return self

    def worker_clock(self):
        """Estimate head minus worker monotonic time on the idle SSH stream."""
        worker=self.procs[1]
        samples=[]
        for _ in range(7):
            before=time.monotonic_ns()
            print('SYNC',file=worker.stdin,flush=True)
            remote,=receive(worker,'SYNC')
            after=time.monotonic_ns()
            samples.append((after-before,(before+after)//2-remote))
        rtt,offset=min(samples)
        return dict(offset_ns=offset,rtt_ns=rtt)

    def command(self,label):
        if label is not None:
            if self.current is not None or label in self.labels:
                raise ValueError('duplicate or overlapping replay')
            self.labels.add(label)
            self.current=label
            self.count+=1
        elif self.current is None:
            raise ValueError('no active replay')
        action,ack=('START','READY') if label is not None else ('STOP','DONE')
        sync=self.worker_clock() if label is not None else None
        t=time.time_ns()
        for p in self.procs:
            print(action,file=p.stdin,flush=True)
        for p in self.procs:
            if receive(p,ack)!=[self.count]:
                raise RuntimeError('host sequence mismatch')
        end=time.time_ns()
        if label is None:
            sync=self.worker_clock()
        with (self.path/'replays.jsonl').open('a') as f:
            print(json.dumps(dict(action=action,cycle=self.count,label=self.current,
                                  request_ns=t,ack_ns=end,worker_clock=sync)),file=f)
        if label is None:
            self.current=None

    def close(self):
        for p in self.procs:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
        for p in self.procs:
            try:
                p.wait(25)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
        sp.run(['rsync','-a','-e','ssh -oBatchMode=yes -oStrictHostKeyChecking=yes',WORKER+':'+self.remote+'/worker',str(self.path)+'/'],check=True,timeout=180)
        if any(p.returncode for p in self.procs):
            raise RuntimeError('host agent failed')

    def __exit__(self,*exc):
        try:
            if self.current is not None and not any(exc):
                self.command(None)
        finally:
            self.close()

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--seconds',type=float,default=2.5)
    parser.add_argument('--cycles',type=int,default=2)
    a=parser.parse_args()
    with Monitor(a.output) as monitor:
        for i in range(a.cycles):
            monitor.command(f'smoke-{i+1}')
            time.sleep(a.seconds)
            monitor.command(None)
            print('completed cycle',i+1,flush=True)
