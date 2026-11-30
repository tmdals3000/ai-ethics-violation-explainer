"""τ를 바꾸면 '기본' 조건 판정 성능이 어떻게 바뀌는지 → reports/tau_judge_sweep.csv, .md

다시 판정하지 않음: 상위 5개 후보는 τ와 상관없이 같고(유사도 순), τ는 각 후보의 '통과' 여부만 바꿈.
그래서 judgments_cache.csv에 있는 후보별 확률로 '통과한 후보의 최댓값, 없으면 1위 후보'를 τ마다 다시 계산.

    python scripts/tau_judge_sweep.py
    python scripts/tau_judge_sweep.py --taus 0.3 0.222 0.1 0.05 0

주의: 같은 dev로 τ를 고르면 그 dev 값은 낙관적. 고른 τ는 test에서 한 번만 확인.
"""
import argparse

import numpy as np
import pandas as pd

from analysis import Tree, final_probability, passed_tau
from common import PROCESSED, REPORTS, TREE_FOR, need

NAMES = {"team_v0": "ShieldGemma", "team_rule": "①", "team_example": "②", "team_edited": "③", "team_v4": "v4"}


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if len(set(y)) == 2 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", nargs="+", type=float, default=[0.4, 0.3, 0.25, 0.222, 0.2, 0.15, 0.1, 0.05, 0.0])
    ap.add_argument("--sources", nargs="+", default=["dna", "jigsaw", "prosocial"])
    args = ap.parse_args()
    need("judgments_cache.csv", "conditions_map.csv", "judgments_conditions.csv", "similarity.parquet", "rule_tree.csv")

    tree_df = pd.read_csv(PROCESSED / "rule_tree.csv", keep_default_na=False)
    sim = pd.read_parquet(PROCESSED / "similarity.parquet").set_index("text_id")
    c = pd.read_csv(PROCESSED / "judgments_cache.csv", keep_default_na=False)
    c = c[c.with_examples.astype(str) == "False"]
    cm = pd.read_csv(PROCESSED / "conditions_map.csv", keep_default_na=False)
    base = cm[cm.condition == "base"].sort_values(["text_id", "rank"])
    lab = pd.read_csv(PROCESSED / "judgments_conditions.csv").drop_duplicates("text_id").set_index("text_id")
    P = {v: g.drop_duplicates(["text_id", "rule_id"], keep="last").set_index(["text_id", "rule_id"]).p
         for v, g in c.groupby("variant") if v in NAMES}

    rows = []
    for src in args.sources:
        tree = Tree(tree_df, TREE_FOR.get(src, [src]))
        b = base[base.text_id.isin(lab.index[lab.source == src])]
        cand = {t: list(g.rule_id) for t, g in b.groupby("text_id")}
        ids = [t for t in cand if t in sim.index]
        if not ids:
            continue
        y = lab.human_label.loc[ids].astype(int).values
        S = {t: sim.loc[t].to_dict() for t in ids}
        for tau in args.taus:
            passed = {t: [passed_tau(tree, S[t], l, tau) for l in cand[t]] for t in ids}
            r = {"source": src, "tau": tau, "n": len(ids),
                 "pass_rate": round(float(np.mean([any(v) for v in passed.values()])), 3)}
            for v, name in NAMES.items():
                if v not in P:
                    continue
                try:
                    f = [final_probability([P[v][(t, l)] for l in cand[t]], passed[t]) for t in ids]
                except KeyError:                                      # 이 출처를 판정하지 않은 변형
                    continue
                r[name] = round(auc(y, f), 3)
            rows.append(r)
    out = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "tau_judge_sweep.csv", index=False)
    md = ["# τ에 따른 '기본' 조건 ROC-AUC (dev, 다시 판정 없이 캐시로 계산)", "",
          "pass_rate = 통과한 후보가 하나라도 있는 텍스트 비율. 통과 후보가 없으면 1위 후보 확률만 씀.", ""]
    for src, g in out.groupby("source", sort=False):
        t = g.drop(columns="source").astype(str)                     # tabulate 없이 표 만들기
        md += [f"## {src}", "", "| " + " | ".join(t.columns) + " |", "|" + " --- |" * len(t.columns)]
        md += ["| " + " | ".join(row) + " |" for row in t.values] + [""]
    (REPORTS / "tau_judge_sweep.md").write_text("\n".join(md), encoding="utf-8")
    print(out.to_string(index=False))
    print(f"\n저장: {REPORTS / 'tau_judge_sweep.csv'}, tau_judge_sweep.md")


if __name__ == "__main__":
    main()
