"""Strict, batched MSMT17 OSNet feature extraction; no image/weight fallback.

Reads sidecars and writes each scenario's cache at the paths listed in
results/cohort_inputs.json. Existing caches are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from stgn.identity import OSNetEmbedder

ROOT = Path(__file__).resolve().parent.parent
INPUTS = json.loads((ROOT/'results'/'cohort_inputs.json').read_text())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    torch.set_num_threads(1)
    assert Path(OSNetEmbedder.WEIGHTS).is_file()
    emb = OSNetEmbedder()
    weights_sha = hashlib.sha256(Path(emb.WEIGHTS).read_bytes()).hexdigest()
    for name, entry in INPUTS.items():
        if args.only and name not in args.only.split(','):
            continue
        target = ROOT/entry['appearance_cache']
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        (target.parent/'weights_sha256.txt').write_text(weights_sha)
        tensors, vectors = [], []
        def flush():
            if not tensors:
                return
            with torch.inference_mode():
                fs = emb.model(torch.stack(tensors).to(emb.device)).float().cpu()
                fs = fs / fs.norm(dim=1, keepdim=True).clamp_min(1e-8)
            vectors.extend(fs.numpy())
            tensors.clear()
        for clip in entry['sidecars']:
            for line in (ROOT/clip).read_text().splitlines():
                r = json.loads(line)
                if not r['detections']:
                    continue
                with Image.open(r['image_path']) as image:
                    image = image.convert('RGB')
                    for det in r['detections']:
                        box = tuple(int(v) for v in det['bbox'])
                        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                            flush()
                            vectors.append(np.zeros(512, dtype=np.float32))
                            continue  # exactly matches the frozen OSNet crop guard
                        crop = image.crop(box).resize((128,256))
                        t = torch.from_numpy(np.array(crop, copy=True)).permute(2,0,1).float()/255
                        tensors.append((t-emb.mean)/emb.std)
                        if len(tensors) == 32:
                            flush()
        flush()
        np.savez_compressed(target, embeddings=np.asarray(vectors, dtype=np.float32))
        print('CACHED', name, len(vectors), flush=True)

if __name__ == '__main__':
    main()
