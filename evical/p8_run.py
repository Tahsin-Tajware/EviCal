"""Protocol P8 driver (configs/protocol_P8_baselines.json): Cardigan and IDLP baselines on Kaggle.

python -m evical.p8_run --fw <fw> --data data_gencc --out p8 --work p8_work [--idlp_repo IDLP] [--mini]
Stages: select (validation grid, writes P8_SELECTED.json before any test scoring) -> sealed -> temporal -> patients
        -> octave_parity (the authors' unchanged Train.m on toy data, if Octave is available) -> report.
No ECP / ECP-v2 setting is touched. Every result is written with a completion receipt (p7_run.save_both).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import traceback

import numpy as np
import torch

from . import p8_baselines as P8
from . import q1_specs
from .gencc_data import GenCC
from .metrics import evaluate
from .p5_run import build, write_meta
from .p6_run import _patients
from .p7_run import complete, save_both
from .q1_common import Status, log
from .q1_data import RawStore
from .q1_sealed import sealed_B, write_query_meta

SEEDS = (2022, 2023, 2024)
CARD_ALPHA = (0.5, 0.6, 0.69, 0.75, 0.8, 0.9)
CARD_MID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
CARD_WIDTH = (0.05, 0.1, 0.2)
IDLP_ALPHA = (0.1, 0.5, 0.9)
IDLP_GAMMA = (0.0, 1.0, 100.0, 1000.0)


def free():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def r15(B, S, Q):
    return float(evaluate(S, Q, {}, {int(q): B.val_pos[int(q)] for q in Q})["mean"]["R@15"])


def card_configs(mini):
    scales = [None] + [(m, w) for m in CARD_MID for w in CARD_WIDTH]
    alphas = CARD_ALPHA
    if mini:
        scales, alphas = [None, (0.3, 0.1)], (0.69, 0.9)
    return [(a, s) for a in alphas for s in scales]


def card_key(c):
    a, s = c["alpha"], c["scale"]
    return (-round(c["val_R15"], 9), abs(a - P8.CARDIGAN_DEFAULT["alpha"]), s is None, tuple(s) if s else (0, 0))


def idlp_key(c):
    return (-round(c["val_R15"], 9), abs(c["alpha"] - P8.IDLP_DEFAULT["alpha"]),
            abs(np.log10(c["gamma"] + 1) - np.log10(P8.IDLP_DEFAULT["gamma"] + 1)))


def select(data_dir, out, mini):
    """Validation grid for both methods; the chosen settings are written before any test scoring."""
    sel_path = os.path.join(out, "P8_SELECTED.json")
    if os.path.exists(sel_path):
        return json.load(open(sel_path))
    return select_on(GenCC(data_dir), out, mini)


def select_on(B, out, mini):
    sel_path = os.path.join(out, "P8_SELECTED.json")
    Q = B.val_queries[:12] if mini else B.val_queries
    tie = P8.popularity_tie(B)
    # Cardigan: one LU factorisation per alpha, every similarity scaling solved against it
    t = time.time()
    diff = P8.CardiganDiffusion(P8.consistency_S(P8.ppi_matrix(B)))
    sim = P8.disease_similarity(B, Q)
    grid_c = []
    for a, s in card_configs(mini):
        S = diff.solve(P8.cardigan_labels(B, sim, s), a) + tie[None, :]
        grid_c.append(dict(alpha=a, scale=list(s) if s else None, val_R15=r15(B, S, Q)))
        log(f"Cardigan alpha={a} scale={s}: val R@15 {grid_c[-1]['val_R15']:.4f}")
    del diff; free()
    log(f"Cardigan grid: {len(grid_c)} settings in {(time.time() - t) / 60:.1f} min")
    json.dump(grid_c, open(os.path.join(out, "GRID_cardigan.json"), "w"), indent=1)
    # IDLP: alpha' = alpha, gamma' = gamma, selection on seed 2022 (as the GNN epochs)
    t = time.time()
    inputs = P8.idlp_inputs(B)
    grid_i = []
    for a in (IDLP_ALPHA[:1] if mini else IDLP_ALPHA):
        for g in (IDLP_GAMMA[-1:] if mini else IDLP_GAMMA):
            S, info = P8.idlp_scores(B, Q, a, g, SEEDS[0], inputs=inputs, max_ite=2 if mini else 20, tie=tie)
            ok = info["finite"] and np.isfinite(S).all()
            grid_i.append(dict(alpha=a, gamma=g, val_R15=r15(B, S, Q) if ok else -1.0, **info))
            log(f"IDLP alpha={a} gamma={g}: val R@15 {grid_i[-1]['val_R15']:.4f} {info}")
            free()
    log(f"IDLP grid: {len(grid_i)} settings in {(time.time() - t) / 60:.1f} min")
    json.dump(grid_i, open(os.path.join(out, "GRID_idlp.json"), "w"), indent=1)
    ok_i = [g for g in grid_i if g["val_R15"] >= 0]
    sel = dict(Cardigan=sorted(grid_c, key=card_key)[0], IDLP=sorted(ok_i, key=idlp_key)[0] if ok_i else None,
               rule="highest mean validation Recall@15 (620 diseases, development package); ties -> closest to the "
                    "authors' default; IDLP selected on seed 2022", n_queries=int(len(Q)),
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(sel, open(sel_path, "w"), indent=1)
    log("P8 selected:", json.dumps({k: sel[k] for k in ("Cardigan", "IDLP")}))
    return sel


def score_setting(B, Q, pos, o, sel, mini):
    """Both baselines at the selected settings on one evaluation setting (results + receipts in o)."""
    tie = P8.popularity_tie(B)
    c = sel["Cardigan"]
    name = "Cardigan_s2022"
    if not complete(o, name, Q):
        S = P8.cardigan_scores(B, Q, c["alpha"], tuple(c["scale"]) if c["scale"] else None, tie=tie)
        save_both(o, name, S, Q, pos, config=dict(alpha=c["alpha"], scale=c["scale"]))
        del S; free()
    i = sel["IDLP"]
    if i is None:
        log("IDLP: no setting finished on validation; nothing to score")
        return
    inputs = None
    for s in (SEEDS[:1] if mini else SEEDS):
        name = f"IDLP_s{s}"
        if complete(o, name, Q):
            continue
        inputs = inputs or P8.idlp_inputs(B)
        S, info = P8.idlp_scores(B, Q, i["alpha"], i["gamma"], s, inputs=inputs, max_ite=2 if mini else 20, tie=tie)
        if not info["finite"]:
            log(f"IDLP seed {s}: failed ({info}); recorded, not scored")
            os.makedirs(os.path.join(o, "failed"), exist_ok=True)                 # subfolder: load_arms must not see it
            json.dump(dict(name=name, failed=info), open(os.path.join(o, "failed", f"{name}.json"), "w"), indent=1)
            continue
        save_both(o, name, S, Q, pos, config=dict(alpha=i["alpha"], gamma=i["gamma"], seed=s), idlp=info)
        del S; free()


def octave_parity(out, repo):
    """The authors' unchanged Train.m + Initialize_Y_prince.m (Octave) against our port, on toy data."""
    res = dict(status="not run")
    octave = shutil.which("octave") or shutil.which("octave-cli")
    if not octave or not repo or not os.path.isdir(os.path.join(repo, "3_code")):
        res["reason"] = "octave not installed" if not octave else "IDLP repository not available"
        return res
    import scipy.io as sio
    work = os.path.join(out, "octave_toy"); os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(7)
    ng, nphen = 60, 30
    G = (rng.random((ng, nphen)) < 0.06).astype(float)
    X = rng.random((nphen, 12)) * (rng.random((nphen, 12)) < 0.4)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    W2 = Xn @ Xn.T
    W1 = np.triu((rng.random((ng, ng)) < 0.05).astype(float), 1); W1 = W1 + W1.T; W1[:5] = 0; W1[:, :5] = 0
    Yinit = rng.random((ng, nphen))
    rows = []
    for a, g in ((0.1, 1000.0), (0.5, 1.0), (0.9, 0.0)):
        sio.savemat(os.path.join(work, "toy.mat"), dict(G=G, W2=W2, W1=W1, Yinit=Yinit, alpha=a, gamma=g, max_ite=20.0))
        m = os.path.join(work, "run_toy.m")
        open(m, "w").write(
            f"addpath('{repo}/3_code/methods/IDLP'); addpath('{repo}/3_code/common_tool_function');\n"
            f"load('{work}/toy.mat');\nYhat = Initialize_Y_prince(G, W2);\n"
            "cv = {[alpha; gamma; alpha; gamma]; 0; max_ite; 1; 1; 4};\nmct = {G; W2; W1; 0; 0; 0; {Yhat}};\n"
            "learned = Train(cv, mct, {G}, {Yinit}, 1);\nY = learned{1,1};\n"
            f"save('-mat7-binary', '{work}/out.mat', 'Y', 'Yhat');\n")
        p = subprocess.run([octave, "--no-gui", "--quiet", m], capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or not os.path.exists(os.path.join(work, "out.mat")):
            return dict(status="failed", stderr=p.stderr[-1500:], stdout=p.stdout[-500:])
        o = sio.loadmat(os.path.join(work, "out.mat"))
        yh = P8.prince_init(G, W2)
        t = lambda M: torch.tensor(M, dtype=torch.float64)
        Y, _ = P8.idlp_core(t(yh.astype(np.float64)), t(W1), t(W2), t(Yinit), a, g, a, g, 20)
        Y = Y.numpy()
        rows.append(dict(alpha=a, gamma=g, prince_max_abs_diff=float(np.abs(yh - o["Yhat"]).max()),
                         Y_max_abs_diff=float(np.abs(Y - o["Y"]).max()), Y_scale=float(np.abs(o["Y"]).max())))
        os.remove(os.path.join(work, "out.mat"))
    ok = all(r["prince_max_abs_diff"] < 1e-6 and r["Y_max_abs_diff"] <= 1e-5 * max(r["Y_scale"], 1e-12) for r in rows)
    return dict(status="passed" if ok else "differs", octave=octave, rows=rows)


def report(out):
    lines = ["# P8: Cardigan and IDLP baselines (Kaggle part)", "",
             "Protocol `configs/protocol_P8_baselines.json`. Contrasts against ECP are computed locally (p8_local).", ""]
    sel = os.path.join(out, "select", "P8_SELECTED.json")
    if os.path.exists(sel):
        s = json.load(open(sel))
        lines += ["## Selected on validation", "", "```json", json.dumps({k: s[k] for k in ("Cardigan", "IDLP")}, indent=1),
                  "```", ""]
    lines += ["## Mean Recall@15 per setting", "", "| setting | arm | seeds | R@15 |", "|---|---|---|---|"]
    for setting in ("sealed", "temporal", "patients"):
        d = os.path.join(out, setting)
        if not os.path.isdir(d):
            continue
        vals = {}
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and f.startswith(("Cardigan_s", "IDLP_s")):
                r = json.load(open(os.path.join(d, f)))
                vals.setdefault(r["arm"], []).append(r["mean"]["R@15"])
        for arm, v in vals.items():
            lines.append(f"| {setting} | {arm} | {len(v)} | {np.mean(v):.4f} |")
    op = os.path.join(out, "octave", "OCTAVE_PARITY.json")
    if os.path.exists(op):
        lines += ["", "## Octave parity (authors' Train.m on toy data)", "", "```json", open(op).read(), "```"]
    open(os.path.join(out, "README_P8.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", required=True); ap.add_argument("--data", default="data_gencc")
    ap.add_argument("--out", required=True); ap.add_argument("--work", default="/kaggle/working/p8_work")
    ap.add_argument("--idlp_repo", default=None); ap.add_argument("--stages", default="all")
    ap.add_argument("--deadline", type=float, default=time.time() + 11 * 3600); ap.add_argument("--mini", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    for f in ("pmid_years.json", "hp.obo", "all_phenopackets.zip"):
        for src in (os.path.join("p4_inputs", f), os.path.join("p4_inputs", f + ".bin")):
            if os.path.exists(src) and not os.path.exists(os.path.join(a.work, f)):
                shutil.copy(src, os.path.join(a.work, f))
    st = Status(os.path.join(a.out, "STATUS.json"))
    stages = (["select", "sealed", "temporal", "patients", "octave_parity", "report"] if a.stages == "all"
              else a.stages.split(","))
    store = RawStore(a.fw)
    mini = a.mini
    for stage in stages:
        if st.get(stage) == "done" and stage != "report":      # the report is cheap and always rebuilt
            log("skip (done):", stage); continue
        left = (a.deadline - time.time()) / 60
        if stage != "report" and left < 20 and not mini:
            st.set(stage, "skipped_time"); continue
        log(f"===== P8 stage {stage} (time left {left:.0f} min) =====")
        t = time.time()
        try:
            if stage == "select":
                o = os.path.join(a.out, "select"); os.makedirs(o, exist_ok=True)
                select(a.data, o, mini)
            elif stage in ("sealed", "temporal", "patients"):
                sel = json.load(open(os.path.join(a.out, "select", "P8_SELECTED.json")))
                o = os.path.join(a.out, stage); os.makedirs(o, exist_ok=True)
                if stage == "sealed":
                    B, Q, pos = sealed_B(store, a.data)
                    if mini:
                        Q = Q[:12]; B.val_queries = Q; B.val_pos = {int(x): pos[int(x)] for x in Q}
                    write_query_meta(store, B, o)
                else:
                    if stage == "temporal":
                        year, _ = q1_specs.pmid_years(store, os.path.join(a.work, "pmid_years.json"), fetch=False)
                        spec, emap = q1_specs.temporal_spec(store, year, T=2021)[0], {}
                    else:
                        spec, emap = _patients(store, a.work, mini)
                    B = build(store, a.work, f"p8_{stage}" + ("_mini" if mini else ""), spec, mini)
                    write_meta(store, B, o, emap)
                    Q = B.val_queries
                pos = {int(x): B.val_pos[int(x)] for x in Q}
                score_setting(B, Q, pos, o, sel, mini)
            elif stage == "octave_parity":
                o = os.path.join(a.out, "octave"); os.makedirs(o, exist_ok=True)
                r = octave_parity(o, a.idlp_repo)
                json.dump(r, open(os.path.join(o, "OCTAVE_PARITY.json"), "w"), indent=1)
                log("octave parity:", r.get("status"), r.get("reason", ""))
            elif stage == "report":
                report(a.out)
            st.set(stage, "done", minutes=round((time.time() - t) / 60, 1))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            st.set(stage, "failed", error=repr(e)[:800], minutes=round((time.time() - t) / 60, 1))
            free()
    log("P8 STATUS:", json.dumps({k: v["status"] for k, v in st.s.items()}))


if __name__ == "__main__":
    main()
