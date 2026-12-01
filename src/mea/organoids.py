"""Several organoids on one chip: sorter folder + organoids.json -> one sorter folder per organoid.

Each organoid folder holds only its units and spikes, so downstream treats it as its own recording.
"""
from __future__ import annotations
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .discovery import STAGE_OF, VARIANTS
from .io.kilosort import FILES

ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def check_id(oid):
    """Raise ValueError unless `oid` is a usable organoid ID (folder-safe, no stage suffix)."""
    oid = str(oid)
    if not ID_RE.match(oid):
        raise ValueError(f"organoid ID {oid!r}: use only letters, digits, '-' and '_'")
    if oid in VARIANTS or any(("_" + oid).endswith(s) for s in STAGE_OF):
        raise ValueError(f"organoid ID {oid!r} clashes with a pipeline file suffix")


def read_regions(path):
    """organoids.json -> list of {id, clusters}; IDs valid and unique, no cluster in two organoids."""
    d = json.loads(Path(path).read_text())
    orgs = d.get("organoids") or []
    if not orgs:
        raise ValueError(f"{path} defines no organoids")
    ids, seen = [], {}
    for o in orgs:
        check_id(o["id"])
        if o["id"] in ids:
            raise ValueError(f"{path}: organoid ID {o['id']!r} is used twice")
        ids.append(o["id"])
        for c in o["clusters"]:
            if int(c) in seen:
                raise ValueError(f"{path}: cluster {c} is in organoids {seen[int(c)]!r} and {o['id']!r}")
            seen[int(c)] = o["id"]
    return [{"id": str(o["id"]), "clusters": np.asarray(o["clusters"], np.int64)} for o in orgs]


def split(sort_dir, regions_json, out_root):
    """Write out_root/<prefix>_<id>/ per organoid -> summary dict; the source folder is not changed."""
    src = Path(sort_dir)
    prov_f = src / "sort_provenance.json"
    prov = json.loads(prov_f.read_text()) if prov_f.exists() else {}
    prefix = prov.get("recording") or src.name
    orgs = read_regions(regions_json)

    meta = pd.read_csv(src / "metadata.csv")
    ids = np.asarray(meta["new_cluster_id"] if "new_cluster_id" in meta else meta["cluster_id"], np.int64)
    unknown = sorted(set(np.concatenate([o["clusters"] for o in orgs]).tolist()) - set(ids.tolist()))
    if unknown:
        raise ValueError(f"{regions_json} names {len(unknown)} clusters absent from "
                         f"{src / 'metadata.csv'} (first: {unknown[:5]}); it was drawn on another sort")
    times = np.load(src / "spike_times.npy")
    labels = np.load(src / "spike_clusters.npy")
    wf = src / "waveforms.npy"
    waves = np.load(wf, allow_pickle=True) if wf.exists() else None
    if waves is not None and len(waves) != len(meta):
        waves = None                                        # not row-aligned; the importer would ignore it too

    out_root = Path(out_root)
    rows, n_spk = [], 0
    for o in orgs:
        dest = out_root / f"{prefix}_{o['id']}"
        if dest.exists():
            shutil.rmtree(dest)                             # a re-split replaces the earlier one
        dest.mkdir(parents=True)
        keep_unit = np.isin(ids, o["clusters"])
        keep_spk = np.isin(labels.ravel(), o["clusters"])
        np.save(dest / "spike_times.npy", times.ravel()[keep_spk].reshape(-1, *times.shape[1:]))
        np.save(dest / "spike_clusters.npy", labels.ravel()[keep_spk].reshape(-1, *labels.shape[1:]))
        meta[keep_unit].to_csv(dest / "metadata.csv", index=False)
        shutil.copyfile(src / "recording_data.csv", dest / "recording_data.csv")   # content only; network shares refuse copystat
        if waves is not None:
            np.save(dest / "waveforms.npy", waves[keep_unit])
        p = {**prov, "recording": dest.name, "chip": prefix, "organoid": o["id"],
             "n_units": int(keep_unit.sum()), "split_from": str(src)}
        (dest / "sort_provenance.json").write_text(json.dumps(p, indent=2))
        rows.append({"id": o["id"], "folder": str(dest), "n_units": int(keep_unit.sum()),
                     "n_spikes": int(keep_spk.sum())})
        n_spk += int(keep_spk.sum())

    assigned = np.isin(ids, np.concatenate([o["clusters"] for o in orgs]))
    n_left = int((~np.isin(labels.ravel(), ids[assigned])).sum())
    if n_spk + n_left != labels.size:
        raise RuntimeError(f"split lost spikes: {n_spk} written + {n_left} left out != {labels.size}")
    missing = [f for o in rows for f in FILES if not (Path(o["folder"]) / f).exists()]
    if missing:
        raise RuntimeError(f"split wrote incomplete folders (missing {missing[:3]})")
    return {"prefix": prefix, "organoids": rows,
            "n_units": len(meta), "n_units_unassigned": int((~assigned).sum()),
            "n_spikes": int(labels.size), "n_spikes_unassigned": n_left}
