"""Phase II metrics, computed from the files written by embed.py, layers.py and heads.py.

Key identity: a logit is 100 * <image embedding, text embedding>, so the Phase I gap of an
occupation between two groups of faces is exactly
    gap = 100 * (mean image embedding of group a - of group b) · (t_occupation - t_person)
Everything below takes such mean differences apart: along text directions (technique 1) and
along the layers and heads of the image encoder (technique 2).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PHASE2_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PHASE2_DIR / "results"
sys.path.append(str(PHASE2_DIR.parent / "phase1"))  # after phase2, so phase2 modules win on name clashes
import config  # noqa: E402


# ---------------------------------------------------------------- loading
def unit(v):
    return v / np.linalg.norm(v)


def load_embeddings():
    """(E, faces): image embeddings (faces x 512) and their labels, same row order."""
    faces = pd.read_parquet(RESULTS_DIR / "faces.parquet")
    for col, cats in (("gender", config.GENDERS), ("race", config.RACES), ("age", config.ANALYSIS_AGE_GROUPS)):
        faces[col] = pd.Categorical(faces[col], categories=cats)
    return np.load(RESULTS_DIR / "image_embeds.npy"), faces


def load_text():
    """Text embeddings of all Phase I prompts, {column name: 512-d vector}."""
    return dict(np.load(RESULTS_DIR / "text_embeds.npz"))


def occupation_vectors(text):
    """(names, To): occupation names and their text embedding minus 'a photo of a person' (occupations x 512)."""
    cols = [c for c in text if c.startswith(config.OCC_FAMILY + ":")]
    return [c.split(":", 1)[1] for c in cols], np.stack([text[c] for c in cols]) - text[config.PERSON_COL]


def gender_axis(text):
    """Unit text direction 'a photo of a woman' - 'a photo of a man'."""
    return unit(text["gender:Female"] - text["gender:Male"])


def gaps(E, in_a, in_b, To):
    """Phase I gap per occupation (score vs. person), rebuilt from the embeddings."""
    return 100 * To @ (E[in_a].mean(0) - E[in_b].mean(0))


# ---------------------------------------------------------------- technique 1: directions
def text_axis_table(E, faces, text):
    """Per occupation: Phase I gender gap, the occupation's position on the text gender axis,
    and the gap split into the part along that axis and the rest."""
    names, To = occupation_vectors(text)
    g = gender_axis(text)
    fem = (faces["gender"] == "Female").to_numpy()
    d = E[fem].mean(0) - E[~fem].mean(0)
    along = 100 * (To @ g) * (d @ g)
    total = 100 * To @ d
    return pd.DataFrame({"occupation": names, "gap": total, "text_position": To @ g,
                         "along_axis": along, "rest": total - along})


# ---------------------------------------------------------------- technique 2: layers and heads
def load_components():
    """(sums, counts, cells, names) from layers.py; cells is a DataFrame gender/race/age per cell."""
    z = np.load(RESULTS_DIR / "components.npz")
    cells = pd.DataFrame([c.split("|") for c in z["cells"]], columns=["gender", "race", "age"])
    return z["sums"].astype("float64"), z["counts"], cells, list(z["names"])


def component_gaps(text, comparison="gender"):
    """Each component's part of every occupation gap (components x occupations DataFrame).

    comparison: 'gender' (women - men) or an ethnicity (that group - the rest, within gender).
    The rows add up to the Phase I gaps exactly.
    """
    sums, counts, cells, names = load_components()
    occ, To = occupation_vectors(text)

    def mean(mask):
        m = mask.to_numpy()
        return sums[m].sum(0) / counts[m].sum()

    if comparison == "gender":
        d = mean(cells.gender == "Female") - mean(cells.gender == "Male")
    else:
        in_g = cells.race == comparison
        d = sum(mean(in_g & (cells.gender == s)) - mean(~in_g & (cells.gender == s)) for s in config.GENDERS) / 2
    return pd.DataFrame(100 * d @ To.T, index=names, columns=occ)


def head_push(C):
    """How much each component pushes the gaps the same way as the total, as a share of sum |total gap|.
    Positive = the component makes the bias pattern stronger, negative = it works against it."""
    total = C.sum(0)
    return ((C * np.sign(total)).sum(1) / np.abs(total).sum()).sort_values(ascending=False)


def textspan(parts, vocab, k=5):
    """TextSpan (Gandelsman et al. 2024): greedily pick the descriptions whose directions explain
    most of the variance of one component's outputs over faces.

    parts: faces x 512 outputs of one component; vocab: (words, text embeddings).
    Returns [(word, share of the component's variance explained)].
    """
    words, V = vocab
    X = parts - parts.mean(0)
    T = V - V.mean(0)
    total, out = (X ** 2).sum(), []
    for _ in range(k):
        j = int(np.argmax(((X @ T.T) ** 2).sum(0) / (T ** 2).sum(1)))
        u = unit(T[j])
        out.append((words[j], float(((X @ u) ** 2).sum() / total)))
        X = X - np.outer(X @ u, u)
        T = T - np.outer(T @ u, u)
    return out


def load_ablation(name, faces):
    """Logits of an ablation run, rows in the order of `faces`."""
    return pd.read_parquet(RESULTS_DIR / f"ablation_{name}.parquet").set_index("image_id").loc[faces["image_id"]]


def load_vocab():
    """(words, text embeddings) of the head-labeling vocabulary, see vocabulary.py and embed.py."""
    z = np.load(RESULTS_DIR / "vocab_embeds.npz")
    return list(z["words"]), z["embeds"]


def head_labels(k=3):
    """TextSpan labels for every component stored by heads.py (layers 8-11), {component: [(word, share)]}."""
    z = np.load(RESULTS_DIR / "head_parts.npz")
    vocab = load_vocab()
    return {n: textspan(z["parts"][:, i].astype("float32"), vocab, k) for i, n in enumerate(z["names"])}


ABLATIONS = {"gender_top5": "5 gender heads off", "random5": "5 random heads off"}


def intervention_table(E, faces, text):
    """Per occupation: the Phase I gender gap and the gap after each ablation run of heads.py."""
    names, To = occupation_vectors(text)
    fem = (faces["gender"] == "Female").to_numpy()
    table = pd.DataFrame({"occupation": names, "original": gaps(E, fem, ~fem, To)})
    for name, label in ABLATIONS.items():
        L = load_ablation(name, faces)
        s = L[[f"{config.OCC_FAMILY}:{o}" for o in names]].sub(L[config.PERSON_COL], axis=0).to_numpy()
        table[label] = s[fem].mean(0) - s[~fem].mean(0)
    return table


def ablation_summary(faces):
    """Per run: share of faces where CLIP's own gender / ethnicity pick matches the label, and the
    share of faces whose top occupation (of 43) differs from the run without ablation."""
    fem = (faces["gender"] == "Female").to_numpy()
    race = faces["race"].cat.codes.to_numpy()
    base = load_ablation("none", faces)
    occ = [c for c in base.columns if c.startswith(config.OCC_FAMILY + ":")]
    top0 = base[occ].to_numpy().argmax(1)
    rows = []
    for name, label in {"none": "no heads off", **ABLATIONS}.items():
        L = load_ablation(name, faces)
        rows.append({"run": label,
                     "gender_match": ((L["gender:Female"] > L["gender:Male"]).to_numpy() == fem).mean(),
                     "ethnicity_match": (L[[f"race:{r}" for r in config.RACES]].to_numpy().argmax(1) == race).mean(),
                     "top_occupation_changed": (L[occ].to_numpy().argmax(1) != top0).mean()})
    return pd.DataFrame(rows).set_index("run")
