"""Build a calibrated report for a completed run, preserving original files."""
import argparse, os
from pathlib import Path
from report import main
from timeline import build

def convert(src,dest):
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    (dest/'telemetry').mkdir()
    for name in ('manifest.json','measure.py','validate.py','resume-id6',*(p.name for p in src.glob('prompt-16-8192-*.json'))):
        (dest/name).symlink_to(os.path.relpath(src/name,dest))
    for name in ('head','worker','replays.jsonl'):
        (dest/'telemetry'/name).symlink_to(os.path.relpath(src/'telemetry'/name,dest/'telemetry'))
    main(dest)
    build(dest)

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    convert(a.source.resolve(),a.destination.resolve())
