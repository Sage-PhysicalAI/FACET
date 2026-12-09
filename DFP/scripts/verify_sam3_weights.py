"""Verify the downloaded public mirror against Meta's public file metadata."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi

root = Path(__file__).resolve().parents[1] / 'datasets/models/sam3'
info = HfApi().model_info('facebook/sam3', files_metadata=True)
files = {s.rfilename: s for s in info.siblings}
records = {}
for path in sorted(root.iterdir()):
    if not path.is_file() or path.name not in files:
        continue
    metadata = files[path.name]
    if metadata.lfs:
        h = hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                h.update(block)
        checksum = h.hexdigest()
        expected = metadata.lfs.sha256
        method = 'sha256'
    else:
        raw = path.read_bytes()
        checksum = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
        expected = metadata.blob_id
        method = 'git_blob_sha1'
    match = checksum == expected
    records[path.name] = {'method': method, 'checksum': checksum, 'official_checksum': expected, 'matches_official': match}
    print(path.name, 'MATCH' if match else 'DIFFERS', method, checksum, flush=True)
    if path.name == 'model.safetensors' and not match:
        raise SystemExit('Mirror weights do not match official weights')
(root / 'download_provenance.json').write_text(json.dumps({'official_repo': 'facebook/sam3', 'official_revision': info.sha, 'weights_source': 'SceneWorks/sam3-mlx@3ed10b164a755c00b1a4d671dde95719c127e1a7', 'config_source': 'research21/sam3@c216c8a7fdbdf6d36ff7d7c69a9d3eccec90b310', 'tokenizer_metadata_source': 'mlx-community/sam3-4bit@53c009b', 'files': records}, indent=2))
