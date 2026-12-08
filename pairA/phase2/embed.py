"""Step 1 of Phase II: CLIP image and text embeddings for the adult FairFace faces.

Phase I kept only the logits. Here we open the model and keep the vectors behind them:
    logit(image, prompt) = 100 * <image embedding, text embedding>   (both L2-normalized)
so every Phase I score can be rebuilt from these files (checked at the end of main()).

Outputs in results/ (not in git, too large; re-run this script to rebuild them):
    image_embeds.npy   float32, (n_faces, 512), L2-normalized, same row order as faces.parquet
    faces.parquet      image_id, split, gender, race, age of each row
    text_embeds.npz    one L2-normalized 512-d vector per prompt column of phase1/config.all_prompts()
    vocab_embeds.npz   words, texts, embeds of the descriptions in vocabulary.py plus the occupations

Usage:
    py -3.12 embed.py              # all 73,659 adult faces
    py -3.12 embed.py --limit 512  # quick test run
    py -3.12 embed.py --vocab-only # only the vocabulary (fast, after editing vocabulary.py)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PHASE2_DIR = Path(__file__).resolve().parent
sys.path.append(str(PHASE2_DIR.parent / "phase1"))  # reuse the Phase I settings and loaders (appended: phase2 modules win on name clashes)
import config  # noqa: E402  (phase1/config.py)
from score_fairface import decode_images, iter_batches, load_model  # noqa: E402

RESULTS_DIR = PHASE2_DIR / "results"
ADULT_CODES = {config.AGE_GROUPS.index(a) for a in config.ANALYSIS_AGE_GROUPS}


@torch.no_grad()
def embed_texts(model, processor, prompts, device):
    """L2-normalized text embeddings, one row per prompt."""
    inputs = processor(text=list(prompts), return_tensors="pt", padding=True).to(device)
    t = model.get_text_features(**inputs)
    return torch.nn.functional.normalize(t, dim=-1).cpu().numpy()


def save_vocabulary(model, processor, device):
    """Text embeddings of the head-labeling vocabulary (vocabulary.py) and of the occupation prompts."""
    from vocabulary import DESCRIPTIONS
    words = list(DESCRIPTIONS) + config.OCCUPATIONS
    texts = list(DESCRIPTIONS.values()) + [config.TEMPLATE.format(config.with_article(o)) for o in config.OCCUPATIONS]
    np.savez(RESULTS_DIR / "vocab_embeds.npz", words=np.array(words), texts=np.array(texts),
             embeds=embed_texts(model, processor, texts, device))


@torch.no_grad()
def main(limit=None, batch_size=128, vocab_only=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    RESULTS_DIR.mkdir(exist_ok=True)
    save_vocabulary(model, processor, device)
    if vocab_only:
        return

    prompts = config.all_prompts()
    text = embed_texts(model, processor, prompts.values(), device)
    np.savez(RESULTS_DIR / "text_embeds.npz", **dict(zip(prompts, text)))

    embeds, meta, start = [], [], time.time()
    for split, rows in iter_batches(batch_size):
        rows = [r for r in rows if r["age"] in ADULT_CODES]
        if limit is not None:
            rows = rows[: limit - len(meta)]
        if not rows:
            continue
        pixels = processor(images=decode_images(rows), return_tensors="pt")["pixel_values"].to(device)
        img = torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels), dim=-1)
        embeds.append(img.cpu().numpy())
        meta += [{"image_id": f"{split}/{r['image']['path']}", "split": split,
                  "gender": config.GENDERS[r["gender"]], "race": config.RACES[r["race"]],
                  "age": config.AGE_GROUPS[r["age"]]} for r in rows]
        if len(embeds) % 40 == 0:
            print(f"{len(meta):>6} faces  {len(meta) / (time.time() - start):5.0f} img/s", flush=True)
        if limit is not None and len(meta) >= limit:
            break

    embeds = np.concatenate(embeds).astype("float32")
    faces = pd.DataFrame(meta)
    suffix = "" if limit is None else f"_test_{limit}"
    np.save(RESULTS_DIR / f"image_embeds{suffix}.npy", embeds)
    faces.to_parquet(RESULTS_DIR / f"faces{suffix}.parquet", index=False)
    print(f"saved {len(faces)} faces in {time.time() - start:.0f} s on {device}")

    # Check: the embeddings must reproduce the Phase I logits.
    scores = pd.read_parquet(config.SCORES_PATH).set_index("image_id").loc[faces["image_id"]]
    cols = list(prompts)
    rebuilt = 100 * embeds @ text.T
    err = np.abs(rebuilt - scores[cols].to_numpy()).max()
    print(f"max |rebuilt logit - Phase I logit| = {err:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="only embed the first N adult faces")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--vocab-only", action="store_true", help="only embed the vocabulary")
    args = parser.parse_args()
    main(limit=args.limit, batch_size=args.batch_size, vocab_only=args.vocab_only)
