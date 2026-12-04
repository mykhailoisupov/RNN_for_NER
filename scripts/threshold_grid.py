"""Threshold and entity-merging grid on saved transformer probabilities: Viterbi alone vs rampart, an O-class weight,
rampart's two span thresholds. Scored on the val posts the runs were trained with (val_size 3000 + Kyiv posts), sample,
and the number of test posts each row changes.

    python -m scripts.threshold_grid models/<run>/probs.npz ...   # several: their mean, as src.ensemble
"""
import argparse

import src.decoding as decoding
from src.dataset import load_eval, load_val_langs
from src.ensemble import average, load_probs
from src.metric import bootstrap_delta, counts_per_post, scores
from src.submission import answers, gold_and_predicted
from src.transformer.train import KEEP_IN_VAL

VAL_SIZE = 3000
O_WEIGHTS = (0.5, 0.8, 1.25, 2.0)
RAMPART = ((0.3, 0.15), (0.5, 0.15), (0.6, 0.3), (0.4, 0.4))   # (MIN_SCORE, EXTEND_SCORE); submitted: 0.4 / 0.15


def o_weighted(w):
    def transform(p):
        q = p.copy()
        q[:, 0] *= w
        return q / q.sum(1, keepdims=True)
    return transform


def main(paths):
    posts, langs = load_eval(), load_val_langs()
    keep = [i for i, lang in enumerate(langs) if i < VAL_SIZE or lang == KEEP_IN_VAL]
    posts["val"] = [posts["val"][i] for i in keep]
    members = []
    for path in paths:
        probs = load_probs(path)
        if len(probs["val"]) != len(keep):                   # the whole val of transformer_kaggle_predict
            probs["val"] = [probs["val"][i] for i in keep]
        members.append(probs)
    probs = {split: average(members, [1.0] * len(members), split) for split in ("val", "sample", "test")}
    base_test = [set(answers(ex, p)) for ex, p in zip(posts["test"], probs["test"])]

    rows = [("rampart 0.4 / 0.15 (submitted)", lambda p: p, {}), ("Viterbi, no rampart", lambda p: p, {"rampart": False})]
    rows += [(f"O weight {w}", o_weighted(w), {}) for w in O_WEIGHTS]
    rows += [(f"rampart {a} / {b}", lambda p: p, {"thresholds": (a, b)}) for a, b in RAMPART]
    base = None
    for label, transform, kw in rows:
        decoding.MIN_SCORE, decoding.EXTEND_SCORE = kw.pop("thresholds", (0.4, 0.15))
        f1 = {}
        for split in ("val", "sample"):
            c = counts_per_post(*gold_and_predicted(posts[split], [transform(p) for p in probs[split]], **kw))
            f1[split] = scores(c)["f1"]
            if split == "val":
                base = c if base is None else base
                low, high = bootstrap_delta(base, c)
        changed = sum(set(answers(ex, transform(p), **kw)) != b
                      for ex, p, b in zip(posts["test"], probs["test"], base_test))
        print(f"{label:32} val {f1['val']:.4f} [{low:+.4f}, {high:+.4f}]  sample {f1['sample']:.4f}  "
              f"test posts changed {changed}", flush=True)
    decoding.MIN_SCORE, decoding.EXTEND_SCORE = 0.4, 0.15


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probs", nargs="+")
    main(parser.parse_args().probs)
