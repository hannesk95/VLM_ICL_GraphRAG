"""PyRadiomics features on the full 3D image + tumour mask, Random Forest on the TRAIN cases of the fold.

Same splits/folds as the VLM runs (uses the same case table). The features do not depend on labels, folds or
--out, so they are extracted once per case and cached as one JSON file per case in a persistent cache folder
(default: <root>/radiomics_cache). Every later call - other folds, other --out, re-runs - only reads them.
The cache key contains the sequences and the extraction settings: changing either triggers a new extraction.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import cases_from_df
from .tasks import get_task

BRAIN_SEQS = ("T1", "T1c", "T2", "FLAIR")


def _settings(kind: str) -> dict:
    s = dict(resampledPixelSpacing=[1, 1, 1], interpolator="sitkBSpline", correctMask=True,
             geometryTolerance=1e-3, label=1)
    if kind == "ct_hu":
        s.update(binWidth=25)                                   # absolute HU scale
    else:                                                       # MRI / 8-bit CT: no absolute intensity scale
        s.update(normalize=True, normalizeScale=100, binWidth=5)
    return s


def cache_file(case, seqs, kind, cache_dir) -> Path:
    key = hashlib.md5(json.dumps([list(seqs), _settings(kind)], sort_keys=True).encode()).hexdigest()[:8]
    return Path(cache_dir) / f"{case.pid}_{key}.json"


def _read(f: Path) -> dict | None:
    try:
        return json.loads(f.read_text())
    except (OSError, json.JSONDecodeError):                     # missing or half-written file -> extract again
        return None


def extract_case(case, seqs, kind, cache_dir) -> dict:
    f = cache_file(case, seqs, kind, cache_dir)
    hit = _read(f) if f.exists() else None
    if hit is not None:
        return hit
    import SimpleITK as sitk
    from radiomics import featureextractor
    ext = featureextractor.RadiomicsFeatureExtractor(**_settings(kind))
    ext.enableAllFeatures()                                      # 'Original' image; add Wavelet/LoG here if wanted
    m = sitk.ReadImage(case.path("seg") or case.path("seg_merged"))
    m = sitk.Cast(m > 0, sitk.sitkUInt8)                         # whole tumour (brain: labels 1+2+4; others: 1/255)
    out = {}
    for i, seq in enumerate(seqs):
        img = sitk.ReadImage(case.path(seq), sitk.sitkFloat32)
        for k, v in ext.execute(img, m).items():
            if k.startswith("diagnostics_") or (i > 0 and "_shape_" in k):   # shape only once (same mask)
                continue
            out[f"{seq}_{k}"] = float(v)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, f)                                           # atomic: an interrupted run never leaves a broken file
    return out


def run_radiomics_rf(df, task, out_dir, cache_dir, seeds=(0,), splits=("val", "test"), n_jobs=4):
    from joblib import Parallel, delayed
    from sklearn.ensemble import RandomForestClassifier
    t = get_task(task)
    seqs = BRAIN_SEQS if task == "brain" else (t.seq,)
    cases = {s: cases_from_df(df, s) for s in ("train", *splits)}
    allc = [c for cs in cases.values() for c in cs]

    todo = [c for c in allc if _read(cache_file(c, seqs, t.kind, cache_dir)) is None]
    print(f"radiomics cache {cache_dir}: {len(allc) - len(todo)} of {len(allc)} cases cached, "
          f"{len(todo)} to extract")
    if todo:
        Parallel(n_jobs=n_jobs)(delayed(extract_case)(c, seqs, t.kind, cache_dir) for c in todo)
    F = pd.DataFrame([extract_case(c, seqs, t.kind, cache_dir) for c in allc], index=[c.pid for c in allc])

    Xtr = F.loc[[c.pid for c in cases["train"]]]
    keep = Xtr.columns[Xtr.nunique() > 1]                        # drop constant features (train only)
    med = Xtr[keep].median()                                     # imputation statistics from train only
    ytr = np.array([c.y for c in cases["train"]])
    print(f"radiomics: {len(keep)} features, {len(ytr)} train cases")
    for seed in seeds:
        rf = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=2,
                                    class_weight="balanced", n_jobs=n_jobs, random_state=seed)
        rf.fit(Xtr[keep].fillna(med).values, ytr)
        for s in splits:
            q = cases[s]
            p = rf.predict_proba(F.loc[[c.pid for c in q], keep].fillna(med).values)[:, 1]
            d = pd.DataFrame(dict(condition="ref_radiomics_rf", seed=seed, split=s, pid=[c.pid for c in q],
                                  y=[c.y for c in q], p_pos=p, p_pos_o0=p, p_pos_o1=np.nan, option_mass=1.0,
                                  n_images=0, n_shots=0, shot_pids="", shot_ys=""))
            f = Path(out_dir) / "predictions" / s / f"ref_radiomics_rf__s{seed}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            d.to_csv(f, index=False)
            print("wrote", f)