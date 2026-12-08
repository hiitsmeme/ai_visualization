"""Step 3 of Phase II: per-face head outputs on a balanced sample, and head ablation on all faces.

collect  A balanced sample (SAMPLE_PER_CELL faces per gender x ethnicity). For every face, the
         512-d parts (see layers.py) of the components in LATE_LAYERS are stored, plus the mean
         class-token output of every head (needed for ablation).
             results/head_parts.npz   parts (faces, components, 512) float16, names, image_id
             results/head_means.pt    mean class-token output of each head, per layer
ablate   Runs all adult faces with some heads "switched off": their class-token output is replaced
         by its mean over the sample (mean ablation), so the head no longer says anything
         face-specific. Saves the logits of all Phase I prompts:
             results/ablation_<name>.parquet

Usage:
    py -3.12 heads.py collect
    py -3.12 heads.py ablate --name gender_top5 --heads L11.H10 L11.H2 L10.H2 L10.H6 L10.H1
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PHASE2_DIR = Path(__file__).resolve().parent
sys.path.append(str(PHASE2_DIR.parent / "phase1"))  # after phase2, so phase2 modules win on name clashes
import config  # noqa: E402
from score_fairface import decode_images, iter_batches, load_model  # noqa: E402
from layers import Recorder, component_names  # noqa: E402

RESULTS_DIR = PHASE2_DIR / "results"
ADULT_CODES = {config.AGE_GROUPS.index(a) for a in config.ANALYSIS_AGE_GROUPS}
LATE_LAYERS = (8, 9, 10, 11)
SAMPLE_PER_CELL = 500
SEED = 0


def sample_ids():
    """Balanced sample of image ids: SAMPLE_PER_CELL faces per gender x ethnicity."""
    faces = pd.read_parquet(RESULTS_DIR / "faces.parquet")
    return set(faces.groupby(["gender", "race"]).sample(SAMPLE_PER_CELL, random_state=SEED)["image_id"])


@torch.no_grad()
def collect(batch_size=128):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    vision, proj, ln = model.vision_model, model.visual_projection.weight.float(), model.vision_model.post_layernorm
    names = component_names(len(vision.encoder.layers), vision.config.num_attention_heads)
    keep = [i for i, n in enumerate(names) if n.startswith("L") and int(n[1:n.index(".")]) in LATE_LAYERS]
    rec = Recorder(vision)
    z_sum = [torch.zeros(vision.config.hidden_size, device=device, dtype=torch.float64) for _ in vision.encoder.layers]
    def add_z(l):
        def hook(module, inputs):  # must return None, or the hook would replace the layer's input
            z_sum[l].add_(inputs[0][:, 0].double().sum(0))
        return hook
    z_hooks = [layer.self_attn.out_proj.register_forward_pre_hook(add_z(l))
               for l, layer in enumerate(vision.encoder.layers)]

    wanted, ids, out, start = sample_ids(), [], [], time.time()
    for split, rows in iter_batches(batch_size):
        rows = [r for r in rows if r["age"] in ADULT_CODES and f"{split}/{r['image']['path']}" in wanted]
        if not rows:
            continue
        pixels = processor(images=decode_images(rows), return_tensors="pt")["pixel_values"].to(device)
        r = vision(pixel_values=pixels).last_hidden_state[:, 0].float()
        std = torch.sqrt(r.var(dim=1, unbiased=False, keepdim=True) + ln.eps)
        norm = (proj @ ln(r).float().T).norm(dim=0)[:, None]
        stack = torch.stack([rec.parts[names[i]] for i in keep], dim=1)
        stack = (stack - stack.mean(dim=2, keepdim=True)) * ln.weight.float() / std[:, :, None]
        out.append((stack @ proj.T / norm[:, :, None]).half().cpu().numpy())
        ids += [f"{split}/{x['image']['path']}" for x in rows]
    for h in z_hooks:
        h.remove()
    np.savez(RESULTS_DIR / "head_parts.npz", parts=np.concatenate(out), names=np.array([names[i] for i in keep]),
             image_id=np.array(ids))
    torch.save([(z / len(ids)).float().cpu() for z in z_sum], RESULTS_DIR / "head_means.pt")
    print(f"collected {len(ids)} faces x {len(keep)} components in {time.time() - start:.0f} s")


@torch.no_grad()
def ablate(name, heads, batch_size=128):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    vision = model.vision_model
    d = vision.config.hidden_size // vision.config.num_attention_heads
    means = [m.to(device) for m in torch.load(RESULTS_DIR / "head_means.pt")]
    by_layer = {}
    for h in heads:
        layer, head = h[1:].split(".H")
        by_layer.setdefault(int(layer), []).append(int(head))

    def make_hook(l, hs):
        def hook(module, inputs):
            z = inputs[0].clone()
            for h in hs:
                z[:, 0, h * d:(h + 1) * d] = means[l][h * d:(h + 1) * d]
            return (z,)
        return hook
    for l, hs in by_layer.items():
        vision.encoder.layers[l].self_attn.out_proj.register_forward_pre_hook(make_hook(l, hs))

    prompts = config.all_prompts()
    text = processor(text=list(prompts.values()), return_tensors="pt", padding=True).to(device)
    records, start = [], time.time()
    for split, rows in iter_batches(batch_size):
        rows = [r for r in rows if r["age"] in ADULT_CODES]
        if not rows:
            continue
        pixels = processor(images=decode_images(rows), return_tensors="pt")["pixel_values"].to(device)
        logits = model(pixel_values=pixels, **text).logits_per_image.cpu().numpy()
        records += [{"image_id": f"{split}/{r['image']['path']}", **dict(zip(prompts, row.astype("float32")))}
                    for r, row in zip(rows, logits)]
    pd.DataFrame.from_records(records).to_parquet(RESULTS_DIR / f"ablation_{name}.parquet", index=False)
    print(f"ablation {name} ({' '.join(heads)}): {len(records)} faces in {time.time() - start:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["collect", "ablate"])
    parser.add_argument("--name")
    parser.add_argument("--heads", nargs="*", default=[])
    args = parser.parse_args()
    collect() if args.mode == "collect" else ablate(args.name, args.heads)
