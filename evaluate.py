"""Evaluate a complete experiment. Labels are first accessed here."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from forecast import ROOT, QUESTIONS, read_scores


def evaluate(out):
    config = json.loads((out / "config.json").read_text())
    rows = []
    for rank in range(config["shards"]):
        path = out / f"part-{rank}.jsonl"
        for uid, variants in read_scores(path):
            for v in variants:
                rows.append((uid, v["template"], v["reversed"], v["log_yes"] - v["log_no"]))
    scores = pd.DataFrame(rows, columns=["id", "template", "reversed", "margin"])
    if scores.empty:
        raise RuntimeError("No predictions. Resume forecast.py before evaluating.")
    wide = scores.pivot(index="id", columns=["template","reversed"], values="margin")
    questions = pd.read_csv(QUESTIONS).set_index("id")
    expected = sorted(questions.index, key=lambda uid: hashlib.sha256(uid.encode()).digest())[:config["limit"]]
    if set(wide.index) != set(expected) or wide.shape[1] != 4 or wide.isna().any().any():
        raise RuntimeError("Incomplete run. Resume forecast.py before evaluating.")
    labels = pd.read_csv(ROOT / "data/labels.csv").set_index("id")
    df = questions.loc[expected].join(labels, validate="one_to_one")
    for key in ["question", "report", "ensemble"]:
        margins = wide if key == "ensemble" else wide[key]
        df[key] = 1 / (1 + np.exp(-margins.mean(axis=1)))
    df["history"] = df.prior_onset_years
    df.to_csv(out / "predictions.csv")
    results = []
    for (target, h), group in df.groupby(["target", "horizon"]):
        y = group.y.to_numpy()
        for method in ["question", "report", "ensemble", "history"]:
            p = group[method].to_numpy()
            row = dict(target=target, horizon=h, method=method, n=len(y),
                       positives=y.sum(), prevalence=y.mean())
            if len(np.unique(y)) == 2:
                row.update(auroc=roc_auc_score(y,p), auprc_ap=average_precision_score(y,p))
            if method != "history":
                p = np.clip(p, 1e-12, 1-1e-12)
                row.update(brier=np.mean((p-y)**2),
                           log_loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
            results.append(row)
    metrics = pd.DataFrame(results)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(metrics.query("method == 'ensemble'").to_string(index=False))


if __name__ == "__main__":
    evaluate(ROOT / (sys.argv[1] if len(sys.argv)>1 else "results"))
