"""Frozen local photo encoder; no customer data, upload, or sales-based training."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


def open_rgb(path):
    with Image.open(path) as original:
        im = ImageOps.exif_transpose(original).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        return Image.alpha_composite(bg, im).convert('RGB')


def encoder(cache):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(Path(cache).resolve()))
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval()
    return model, weights.transforms()


def embed(paths, model, transform, batch_size=32, skipped=None):
    chunks, kept = [], []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            tensors = []
            for index in range(start,min(start+batch_size,len(paths))):
                try:
                    tensors.append(transform(open_rgb(paths[index])))
                    kept.append(index)
                except (OSError,ValueError) as error:
                    if skipped is None: raise
                    skipped.append(dict(path=str(paths[index]),reason=str(error)))
                    print('Excluded unreadable photo:',paths[index],flush=True)
            if not tensors: continue
            batch = torch.stack(tensors)
            features = model(batch)
            features = torch.nn.functional.normalize(features, dim=1)
            chunks.append(features.numpy())
            if start % (batch_size*10) == 0:
                print(f'Encoded {min(start+batch_size,len(paths))}/{len(paths)} photos', flush=True)
    vectors = np.concatenate(chunks).astype(np.float32)
    return vectors if skipped is None else (vectors,kept)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    args = p.parse_args()
    paths = sorted(args.images.rglob('*.png'))
    if not paths:
        raise ValueError('No PNG images found; use the original images folder.')
    if args.output.exists():
        raise FileExistsError('Embeddings already exist. Keep the original run; use a new output name.')
    model, transform = encoder(args.cache)
    skipped = []
    vectors, kept = embed(paths, model, transform, skipped=skipped)
    source_count = len(paths)
    paths = [paths[i] for i in kept]
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, paths=np.array([p.relative_to(args.images).as_posix() for p in paths]), vectors=vectors, sha256=np.array(hashes))
    weights = list((args.cache/'checkpoints').glob('mobilenet_v3_small-*.pth'))
    meta = dict(encoder='torchvision MobileNetV3 Small IMAGENET1K_V1', dimensions=int(vectors.shape[1]), count=len(paths), source_count=source_count, unreadable_images=len(skipped), torch=torch.__version__, preprocessing=str(transform), weights_sha256=hashlib.sha256(weights[0].read_bytes()).hexdigest() if weights else None)
    args.output.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    args.output.with_suffix('.excluded_private.json').write_text(json.dumps(skipped,indent=2),encoding='utf8')
    print(json.dumps(meta,indent=2))


if __name__ == '__main__':
    main()
