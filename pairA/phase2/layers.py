"""Step 2 of Phase II: split every face embedding into what each layer and attention head adds.

In CLIP's vision transformer the class token is a running sum (the residual stream):
    r = r0 + sum over layers l of ( sum over heads h of head_{l,h} + attn_bias_l + mlp_l )
and the image embedding is  e = P · LayerNorm(r) / ||P · LayerNorm(r)||.
With each image's LayerNorm scale (its std) held fixed, LayerNorm is linear, so e splits exactly
into one 512-d part per component (Gandelsman et al. 2024, "Interpreting CLIP's image
representation via text-based decomposition"). Every Phase I logit is then a sum of parts:
    logit(image, prompt) = 100 · sum over components c of <e_c, text embedding>.

A group gap only needs the group means of e_c, so we store per-cell sums instead of per-image
parts (a cell = one gender x ethnicity x age combination):
    results/components.npz   sums (cells, components, 512), counts (cells), cells, names

Usage:
    py -3.12 layers.py              # all adult faces
    py -3.12 layers.py --limit 256  # quick test (also checks that the parts add up to e)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

PHASE2_DIR = Path(__file__).resolve().parent
sys.path.append(str(PHASE2_DIR.parent / "phase1"))  # after phase2, so phase2 modules win on name clashes
import config  # noqa: E402
from score_fairface import decode_images, iter_batches, load_model  # noqa: E402

RESULTS_DIR = PHASE2_DIR / "results"
AGES = config.ANALYSIS_AGE_GROUPS
ADULT_CODES = {config.AGE_GROUPS.index(a) for a in AGES}
CELLS = [(g, r, a) for g in config.GENDERS for r in config.RACES for a in AGES]
CELL_INDEX = {c: i for i, c in enumerate(CELLS)}


def component_names(n_layers, n_heads):
    names = ["embed"]
    for l in range(n_layers):
        names += [f"L{l}.H{h}" for h in range(n_heads)] + [f"L{l}.attn_bias", f"L{l}.mlp"]
    return names + ["final_ln_bias"]


class Recorder:
    """Forward hooks that collect the class-token parts of the residual stream for one batch."""

    def __init__(self, vision):
        self.vision, self.parts = vision, {}
        self.heads = vision.config.num_attention_heads
        hooks = [vision.pre_layrnorm.register_forward_hook(self._save("embed"))]
        for l, layer in enumerate(vision.encoder.layers):
            hooks.append(layer.self_attn.out_proj.register_forward_pre_hook(self._save_heads(l)))
            hooks.append(layer.mlp.register_forward_hook(self._save(f"L{l}.mlp")))
        self.hooks = hooks

    def _save(self, name):
        def hook(module, inputs, output):
            self.parts[name] = output[:, 0].float()
        return hook

    def _save_heads(self, l):
        def hook(module, inputs):
            z = inputs[0][:, 0].float()  # (B, 768): the 12 head outputs side by side, before out_proj
            w = module.weight.float()  # (768, 768)
            d = z.shape[1] // self.heads
            for h in range(self.heads):
                self.parts[f"L{l}.H{h}"] = z[:, h * d:(h + 1) * d] @ w[:, h * d:(h + 1) * d].T
            self.parts[f"L{l}.attn_bias"] = module.bias.float().expand(z.shape[0], -1)
        return hook


@torch.no_grad()
def main(limit=None, batch_size=128):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    vision, proj = model.vision_model, model.visual_projection.weight.float()  # (512, 768)
    ln = vision.post_layernorm
    names = component_names(len(vision.encoder.layers), vision.config.num_attention_heads)
    rec = Recorder(vision)

    sums = torch.zeros(len(CELLS), len(names), proj.shape[0], dtype=torch.float64, device=device)
    counts = torch.zeros(len(CELLS), dtype=torch.long, device=device)
    seen, start, worst = 0, time.time(), 0.0
    for split, rows in iter_batches(batch_size):
        rows = [r for r in rows if r["age"] in ADULT_CODES]
        if limit is not None:
            rows = rows[: limit - seen]
        if not rows:
            continue
        pixels = processor(images=decode_images(rows), return_tensors="pt")["pixel_values"].to(device)
        out = vision(pixel_values=pixels)
        r = out.last_hidden_state[:, 0].float()  # (B, 768) residual stream before the final LayerNorm
        std = torch.sqrt(r.var(dim=1, unbiased=False, keepdim=True) + ln.eps)
        raw = proj @ ln(r).float().T  # (512, B) unnormalized image embedding
        norm = raw.norm(dim=0)[:, None]  # (B, 1)

        stack = torch.stack([rec.parts[n] for n in names[:-1]], dim=1)  # (B, C-1, 768)
        stack = (stack - stack.mean(dim=2, keepdim=True)) * ln.weight.float() / std[:, :, None]
        parts = stack @ proj.T / norm[:, :, None]  # (B, C-1, 512)
        bias = (proj @ ln.bias.float())[None].expand(len(rows), -1) / norm  # (B, 512)
        parts = torch.cat([parts, bias[:, None]], dim=1)  # (B, C, 512)

        if limit is not None:  # check: the parts add up to the normalized image embedding
            e = torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1)
            worst = max(worst, (parts.sum(1) - e).abs().max().item())

        idx = torch.tensor([CELL_INDEX[(config.GENDERS[x["gender"]], config.RACES[x["race"]],
                                        config.AGE_GROUPS[x["age"]])] for x in rows], device=device)
        sums.index_add_(0, idx, parts.double())
        counts.index_add_(0, idx, torch.ones_like(idx))
        seen += len(rows)
        if (seen // len(rows)) % 40 == 0:
            print(f"{seen:>6} faces  {seen / (time.time() - start):5.0f} img/s", flush=True)
        if limit is not None and seen >= limit:
            break

    suffix = "" if limit is None else f"_test_{limit}"
    np.savez(RESULTS_DIR / f"components{suffix}.npz", sums=sums.float().cpu().numpy(), counts=counts.cpu().numpy(),
             cells=np.array(["|".join(c) for c in CELLS]), names=np.array(names))
    print(f"saved {seen} faces, {len(names)} components in {time.time() - start:.0f} s")
    if limit is not None:
        print(f"max |sum of parts - image embedding| = {worst:.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    main(limit=args.limit, batch_size=args.batch_size)
