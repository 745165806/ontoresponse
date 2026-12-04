from pathlib import Path
import json
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent / "run-20261203"
ROOT = OUT.parents[1]
sys.path.insert(0, str(PARENT))
DOMAIN = {"inthewild": 31779, "asv2019_eval": 71237, "asv2021_la": 148176, "df": 611829}


def put_json(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(p)


def pack(p, **items):
    tmp = p.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **items)
    tmp.replace(p)


def load_rows(f):
    with f.open() as s:
        return [json.loads(l) for l in s]


def dir_for(sub, dom):
    p = OUT / sub / dom
    p.mkdir(parents=True, exist_ok=True)
    return p
