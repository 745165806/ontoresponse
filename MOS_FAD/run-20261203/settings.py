"""Frozen data roles and inference interfaces for the MOS-FAD study."""

import os
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PILOT = ROOT / "reports/rawnet2-fusion-paired-20261120"
ROUND = ROOT / "reports/round1-batch-20261113"
VCC = ROOT / "reports/acoustic-response-v2/df-vcc-original-pilot-20261122"
OLD = ROOT / "reports/acoustic-concept-full/run-20261125-094936"
LA = Path(os.environ.get("ONTORESPONSE_ASV_LA_ROOT", "data/asvspoof2019/LA"))
EXPERTS = ["aasist", "ssl_aasist", "rawnet2_retrained"]
VIEWS = ["original", "mp3_64k", "bandwidth_3p4k"]
TESTS = ["inthewild","asv2019_eval","asv2021_la"]
GROUPS = [0,1,2,3,3,3,4,4,4]
WRONG = [0,1,2,3,4,3,4,3,4]
def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]
def dump(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def manifest():
    return rows(RUN/"S/manifest.jsonl")
