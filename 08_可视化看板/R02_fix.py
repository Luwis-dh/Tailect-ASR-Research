import json,os
from pathlib import Path
p=Path('state/events.jsonl')
s=p.read_bytes()
bad=[x for x in s.splitlines() if 'task' not in json.loads(x)]
if bad:
    p.with_name('R02_events.bak').open('xb').write(s)
    p.with_suffix('.tmp').write_bytes(b''.join(x+b'\n' for x in s.splitlines() if x not in bad))
    os.replace(p.with_suffix('.tmp'),p)
import board
assert board.read('state/phase.json').get('task')
print(len(board.snapshot()))