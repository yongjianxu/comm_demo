"""Prepare and launch only the six monitored EP16 replays and six controls."""
import argparse, importlib.util, json, os, re, shutil, subprocess, sys
from pathlib import Path
from monitor import Monitor, ROOT, SRC
from bridge import server

SOURCE=ROOT.parent/'deepseek-sla-benchmark/gin-network-20261221T0859Z/gpi-real-acceptance-1228'
spec=importlib.util.spec_from_file_location('recipe',SOURCE/'sweep.py')
recipe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)

def plan():
    job=next(recipe.matrix())
    assert job['ep']==16 and job['arm']=='resume-id6'
    job.update(points=[(c,8192) for c in (16,64,512)],replays=12)
    return [job]

def prepare(dst):
    jobs=plan()
    # Only the initial report writer depends on the full 26-point sweep.
    def prepare_call(cmd,**kwargs):
        if cmd==['python3','analyze-recovery.py']:
            shutil.copyfile(SRC/'progress.py',dst/'analyze-recovery.py')
        return subprocess.run(cmd,check=True,text=True,**kwargs)
    original=recipe.call
    recipe.call=prepare_call
    try:
        recipe.prepare(dst,jobs)
    finally:
        recipe.call=original
    d=dst/jobs[0]['arm']
    f=d/'controller.py'
    s=f.read_text()
    assert s.count('def reps(c):return 2')==1
    f.write_text(s.replace('def reps(c):return 2','def reps(c):return 4'))
    shutil.copyfile(SRC/'bridge.py',d/'bridge.py')
    f=d/'point.py'
    s=f.read_text()
    start=s.index('    start_ns = time_ns()\n')
    end=s.index('    after_config, after = states()',start)
    assert s[start:end].count('end_ns = time_ns()')==1
    # This copy only executes control mode. Both arms enter the same wrapper.
    middle="""    from bridge import replay as capture
    assert mode == 'control'
    label = Path(output).stem
    enabled = label.endswith(('-r2', '-r3'))
    with capture(label if enabled else None):
        start_ns = time_ns()
        outputs = list(pool.map(runner, range(ranks)))
        end_ns = time_ns()
"""
    f.write_text(s[:start]+middle+s[end:])
    for file in (f,d/'controller.py'):
        compile(file.read_text(),str(file),'exec')
    files=sorted(x for x in d.rglob('*') if x.is_file() and x.name!='stage.sha256' and 'cache' not in x.relative_to(d).parts)
    (d/'stage.sha256').write_text(''.join(f'{recipe.digest(x)}  {x.relative_to(d)}\n' for x in files))
    (dst/'arms.json').write_text(json.dumps({'off':[1,4],'on':[2,3]}))
    print(dst, jobs,flush=True)

def execute(dst):
    if len(str(dst/'ctrl.sock').encode())>=108:
        raise ValueError('Use a shorter run directory name')
    try:
        with Monitor(dst/'telemetry') as mon, server(mon,dst):
            try:
                recipe.execute(dst,plan())
            except SystemExit as e:
                # The upstream launcher ends with a fixed 52-replay status check.
                # Require this smaller matrix to have its own complete ledger.
                if str(e)!='Incomplete points. See recovery/performance.tsv':
                    raise
                assert (dst/'resume-id6/exit').read_text().strip()=='0'
                assert (dst/'recovery/progress.txt').read_text().startswith('12/12 valid')
            assert mon.count==6 and mon.current is None
    finally:
        (dst/'resume-id6/auth.local').unlink(missing_ok=True)
    subprocess.run([sys.executable,str(SRC/'report.py'),str(dst)],check=True)
    subprocess.run([sys.executable,str(SRC/'timeline.py'),str(dst)],check=True)

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable python assertions')
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    dest=args.folder.resolve()
    if dest.parent!=ROOT/'data':
        raise SystemExit('Choose a new folder directly under data/')
    (prepare if args.action=='prepare' else execute)(dest)
