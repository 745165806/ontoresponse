"""Run and resume the 2026-11-24 full GPU acoustic-concept study."""
import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if Path("/tmp/ontoresponse-artifact-deps").is_dir():
    sys.path.append("/tmp/ontoresponse-artifact-deps")
from ontoresponse.common import atomic_json
from scripts.acoustic_concept.inventory import inventory

STAGES = ("inventory", "smoke", "prepare", "verify-development-input", "train-frozen", "train-adapt", "lock", "evaluate", "report")


def stage(name, cfg, out):
    if name == "inventory":
        return inventory(cfg, out)
    if name == "verify-development-input":
        from scripts.acoustic_concept.decoder_repair import verify
        result = verify(json.loads((out/"config.json").read_text()), out, "dev_vcc")
        return dict(checked=result["original_worker_compared"], corrected=len(result["changed"]))
    from scripts.acoustic_concept import experiment
    return getattr(experiment, name.replace("-", "_"))(cfg, out)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", default="configs/acoustic-concept-full.yaml")
    parser.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["output"])
    out.mkdir(exist_ok=True, parents=True)
    for name in STAGES if args.stage == "all" else [args.stage]:
        receipt = out / "execution" / (name + ".json")
        if receipt.is_file() and json.loads(receipt.read_text())["exit_code"] == 0:
            if args.resume:
                continue
            raise FileExistsError(receipt)
        start = time.time()
        result = dict(stage=name, command=shlex.join([sys.executable, *sys.argv]), started=start)
        try:
            result["detail"] = stage(name, cfg, out)
        except BaseException as e:
            atomic_json(receipt, dict(result, exit_code=1, elapsed_s=time.time()-start, error=repr(e)))
            raise
        atomic_json(receipt, dict(result, exit_code=0, elapsed_s=time.time()-start))


if __name__ == "__main__":
    main()
