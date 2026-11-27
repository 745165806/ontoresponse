"""Resolve official roles, study provenance and the fixed grid without reading performance."""
import csv
import io
import json
import shutil
import subprocess
import tarfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from ontoresponse.common import atomic_json, read_jsonl, write_jsonl, unique


def load(path):
    return json.loads(Path(path).read_text())


def task_list(cfg):
    tasks = [dict(phase="linear", model="A16-L", l2=x) for x in cfg["linear"]["l2"]]
    for phase in ("frozen", "adapt"):
        section = cfg[phase]
        for model in section["models"]:
            for seed, lr in [(17, lr) for lr in section["lr"]] + [(29, "development_winner"), (43, "development_winner")]:
                tasks.append(dict(phase=phase, model=model, seed=seed, lr=lr, epochs=section["epochs"]))
    if len(tasks) != 42:
        raise ValueError("Unexpected grid")
    return tasks


def metadata_maps(archive, name, wanted):
    with tarfile.open(archive) as tar:
        with io.TextIOWrapper(tar.extractfile(name)) as stream:
            return {r["ASVspoof_ID"]: r for r in csv.DictReader(stream, delimiter="\t") if r["ASVspoof_ID"] in wanted}


def inventory(cfg, out):
    source = Path(cfg["source_run"]) / "manifests"
    base = yaml.safe_load(Path(cfg["source_config"]).read_text())
    spec = next(r for r in base["experts"] if r["id"] == "ssl_aasist")
    for key in ("checkpoint", "frontend"):
        if not Path(spec[key]).is_file():
            raise FileNotFoundError(spec[key])
    final = load(Path(spec["checkpoint"]).parents[1] / "finalized.json")
    rng = np.random.default_rng(cfg["evaluation"]["case_seed"])
    groups, provenance, cases = {}, {}, []
    seen_originals = set()
    overlap = {}
    archive = base["batch"]["source_map"]
    for role, (manifest, count) in cfg["roles"].items():
        rows = read_jsonl(source / (manifest + ".jsonl"))
        if role in ("dev_vcc", "check_vcc"):
            label = "vcc2018" if role == "dev_vcc" else "vcc2020"
            rows = [r for r in rows if r["source"] == label]
            if any((r["official_subset"],r["trim"],r["codec"]) != ("eval","notrim","nocodec") for r in rows):
                raise ValueError(role)
        if role == "history21la" and any(r["official_phase"] != "eval" for r in rows):
            raise ValueError("Non-eval LA row")
        unique(rows)
        if len(rows) != count:
            raise ValueError((role, len(rows), count))
        if role in ("fit", "dev19"):
            name = "fit" if role == "fit" else "source_val"
            trained = {Path(r["audio_relpath"]).stem for r in read_jsonl(final[name]["manifest_ref"])}
            official = {r["id"] for r in rows}
            if not trained <= official or (role == "fit" and trained != official):
                raise ValueError("Upstream provenance differs")
            provenance[name] = dict(path=final[name]["manifest_ref"], matched=len(trained), official=count)
        if role in ("history19", "history21la"):
            fname = ("ASVspoof2019" if role == "history19" else "ASVspoof2021") + "_LA_VCTK_MetaInfo.tsv"
            mapped = metadata_maps(archive, fname, {Path(r["audio"]).stem for r in rows})
            for r in rows:
                m = mapped[Path(r["audio"]).stem]
                r["acoustic_source"] = next((m[k] for k in ("VCTK_ID","VC_source_VCTK_ID") if m[k] != "-"), None)
        underlying = {r["id"]: ({'vctk:'+r["acoustic_source"]} if r.get("acoustic_source") else set(r.get("source_ids", []))) for r in rows}
        crossing = [r["id"] for r in rows if underlying[r["id"]] & seen_originals]
        if role == "dev19":
            excluded = set(crossing)
            retained = Counter(r["label"] for r in rows if r["id"] not in excluded)
            rules = cfg["selection"]
            if sum(retained.values()) != rules["expected_dev19_selected"] or retained[0] != rules["expected_dev19_selected_real"]:
                raise ValueError(f"Clean development denominator differs from confirmed selection rule: {retained}")
        overlap[role] = dict(matched_ids=crossing, compared_against="fit and earlier development roles", mapping_available=role!="history_itw")
        if role in ("fit", "dev19", "dev_vcc"):
            seen_originals.update(v for vs in underlying.values() for v in vs)
        if role in ("check_vcc", "history19", "history21la", "history_itw"):
            for y in (0,1):
                pool = sorted((r for r in rows if r["label"] == y), key=lambda r:r["id"])
                for idx in rng.choice(len(pool), size=8, replace=False):
                    cases.append(dict(role=role, **{k:pool[idx][k] for k in ("id","audio","label")}))
        groups[role] = dict(source=str(source / (manifest + ".jsonl")), count=len(rows), labels=dict(Counter(r["label"] for r in rows)))
        write_jsonl(out/"manifests"/(role+".jsonl"),rows)
    write_jsonl(out/"evidence/cases.jsonl",cases)
    atomic_json(out/"manifests/overlap.json",overlap)
    atomic_json(out/"runs.json", task_list(cfg))
    atomic_json(out/"selection-policy.json", cfg["selection"])
    devices = subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.total,memory.free,utilization.gpu","--format=csv"], text=True)
    free=shutil.disk_usage(out).free
    atomic_json(out/"config.json",dict(**cfg, provenance=provenance, historical_ssl_epoch=final["selected_epoch"],
        selection_mode_by_weight_origin="A", crop=base["crop"], expert=spec, roles_verified=groups, devices=devices,
        packages={k:version(k) for k in ("torch","numpy","scipy","scikit-learn","fairseq","soundfile")},
        initial_free_bytes=free, cache_budget_bytes=min(80*2**30,free//2)))
    return {k:(v["count"],len(overlap[k]["matched_ids"])) for k,v in groups.items()}
