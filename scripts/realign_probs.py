"""probs.npz made under an older tokenizer -> the same rows for the words src.tokenizer makes now, matched by character
offsets. The 4 ensemble RNNs predicted test before U+3164 (a blank Unicode counts as a letter) became a space: 33 test
posts have one row too many, and src.ensemble can not average them with a model made since.

    python -m scripts.realign_probs <old.npz> ... --out-dir models/ensemble-probs-v1 --commit ed924fd^
"""
import argparse
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

from src.dataset import load_eval
from src.ensemble import load_probs, save_probs


def old_tokenizer(commit):
    """src/text.py of that commit as a module: its tokenize()."""
    module = types.ModuleType("old_text")
    exec(subprocess.run(["git", "show", f"{commit}:src/text.py"], capture_output=True, text=True, check=True).stdout,
         module.__dict__)
    return module.tokenize


def realign(rows, old, new):
    """[old words, 3] -> [new words, 3]: the row of the old word with the same (start, end); none may be missing."""
    where = {(t.start, t.end): k for k, t in enumerate(old)}
    missing = [t.text for t in new if (t.start, t.end) not in where]
    assert not missing, f"words the old tokenizer did not make: {missing}"
    return rows[[where[(t.start, t.end)] for t in new]]


def run(paths, out_dir, commit):
    tokenize = old_tokenizer(commit)
    posts = load_eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        probs = load_probs(path)
        for split, rows in probs.items():
            if [len(r) for r in rows] == [len(p.words) for p in posts[split]]:
                continue
            if len(rows) != len(posts[split]):   # val of another build_dataset: other posts, not other words
                print(f"{path.name} {split}: {len(rows)} posts, now {len(posts[split])}; dropped")
                probs[split] = None
                continue
            fixed, dropped = [], []
            for post, r in zip(posts[split], rows):
                if len(r) == len(post.words):
                    fixed.append(r)
                    continue
                old = tokenize(post.text)
                fixed.append(realign(r, old, post.tokens))
                kept = {(t.start, t.end) for t in post.tokens}
                dropped += [r[k] for k, t in enumerate(old) if (t.start, t.end) not in kept]
            probs[split] = fixed
            print(f"{path.name} {split}: {len(dropped)} rows dropped, max P(not O) of them "
                  f"{max(1 - d[0] for d in dropped):.4f}")
        save_probs(out_dir / path.name, {k: v for k, v in probs.items() if v is not None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--commit", default="ed924fd^", help="the last commit of the tokenizer the probs were made with")
    args = parser.parse_args()
    sys.exit(run(args.probs, args.out_dir, args.commit))
