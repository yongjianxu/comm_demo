"""Small status file for the instrumented copy of the existing EP16 controller."""
import csv
from pathlib import Path
base=Path(__file__).resolve().parent
ledger=base/'resume-id6/ep16/w4a8/sweep-status.tsv'
rows=list(csv.DictReader(ledger.open(),delimiter='\t')) if ledger.exists() else []
n=sum(r['status']=='valid' for r in rows)
(base/'recovery/progress.txt').write_text(f'{n}/12 valid replays, {len(rows)-n} unsuccessful\n')
