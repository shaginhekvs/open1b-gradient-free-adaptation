"""Download the original pinned checkpoint, verifying its recorded size and SHA-256."""
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REV = 'f478f330f171dc5fa30bb772e48c1b9e7507ddc2'
SHA = 'a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa'
SIZE = 6432081672
TARGET = ROOT / 'research/residual-open1b/upstream-source/model.safetensors'

def verify(path):
    assert path.stat().st_size == SIZE, 'Checkpoint size mismatch'
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == SHA, 'Checkpoint hash mismatch'

if __name__ == '__main__':
    if TARGET.exists():
        verify(TARGET)
    else:
        partial = TARGET.with_suffix('.safetensors.part')
        print('Downloading 6.43 GB from the pinned Gensyn checkpoint revision.')
        urllib.request.urlretrieve(f'https://huggingface.co/Gensyn/open-1b-sft/resolve/{REV}/model.safetensors', partial)
        verify(partial)
        partial.replace(TARGET)
    print('Verified:', TARGET)
