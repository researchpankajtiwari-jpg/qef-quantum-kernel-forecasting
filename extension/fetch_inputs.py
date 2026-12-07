"""Fetch the three source artifacts, accepting only the vintage used in the paper."""
import hashlib
import json
import urllib.request
from pathlib import Path
root = Path(__file__).resolve().parent
sources = json.loads((root/'sources.json').read_text())
for name, source in sources.items():
    path = root/name
    data = path.read_bytes() if path.exists() else urllib.request.urlopen(source['url'], timeout=60).read()
    if hashlib.sha256(data).hexdigest() != source['sha256']:
        raise ValueError(f'{name} differs from the study vintage. Use the exact frozen source file.')
    if not path.exists():
        path.write_bytes(data)
