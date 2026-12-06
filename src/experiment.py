"""Shared helpers: config loading, setting resolution, fit/predict."""
import os, time, hashlib, yaml
import numpy as np
from models import get_model, ResidualWrapper

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


def cfg(name):
    return yaml.safe_load(open(os.path.join(CFG_DIR, name)))


def resolve_setting(name, target):
    c = cfg("narx_search.yaml")
    if name == "PV":
        ex = (c.get("selected") or {}).get(target)
        if not ex:
            raise SystemExit(f"No per-variable selection for target '{target}'. Run: python src/narx_search.py --target {target}")
    else:
        ex = c["fixed"][name]
    return {"exog": {k: (int(v[0]), int(v[1])) for k, v in ex.items()}}


def seeds_for(model, seeds):
    return seeds if model in cfg("models.yaml")["stochastic"] else seeds[:1]


def test_hash(tidx):
    return hashlib.md5(np.ascontiguousarray(tidx).tobytes()).hexdigest()[:12]


def fit_predict(model_name, data, tr, te, target, seed, horizon, n_jobs=-1):
    m = get_model(model_name, seed, horizon, n_jobs)
    if target == "residual" and model_name not in ("PERSIST", "SNAIVE"):
        m = ResidualWrapper(m)
    t0 = time.time(); m.fit(data["X"][tr], data["y"][tr]); t_train = time.time() - t0
    t0 = time.time(); pred = m.predict(data["X"][te]); t_pred = time.time() - t0
    return pred, t_train, t_pred, m
