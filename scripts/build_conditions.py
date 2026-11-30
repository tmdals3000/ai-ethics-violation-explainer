"""4가지 조건 판정 목록 만들기 → conditions_map.csv, conditions_jobs.csv (공식 기준 반영)

    기본          유사도 상위 5개 후보 규칙마다 판정 → τ를 넘은 후보의 최댓값, 없으면 상위 1개 (rule_search.csv의 cand_top5)
    규칙 제외     정답 규칙의 중분류를 빼고 같은 방식 (cand_top5_excl) = 처음 보는 규칙
    규칙 문장만   정답 규칙 문장 하나
    규칙 문장 + 예시  정답 규칙 문장 + 위반 2개·비위반 2개 예시 (정책 바로 아래)
대상: DNA·Jigsaw는 네 조건, ProsocialDialog는 정답 규칙이 없어 '기본'만 (규칙 트리에서 찾은 규칙)

예시 (공식 기준)
  - train에서 고름. Jigsaw는 판정할 행에 딸린 예시 (원본 train.csv의 positive/negative_example_1·2)
  - Jigsaw 행에 딸린 예시가 판정할 댓글과 글자까지 같으면(2,029행 중 18행) 정답 유출이라 뺌. --keep-self-examples로 끌 수 있음
  - DNA: train 응답 중 같은 소분류 규칙(없으면 같은 중분류)에서 위반·비위반 2개씩, 판정할 질문(qid)은 제외.
    지금 분할에 train이 없으면 dev에서 고르고 경고 → 팀이 train이 있는 분할을 정하면 다시 실행
  - 후보 규칙마다 예시를 붙여 둠 → 변형 ②(team_example)는 모든 조건에서 예시를 씀
팀이 고친 규칙 문장 (변형 ③): configs/rule_edits.csv (rule_id, new_text, reason)가 있으면 그 문장을 함께 넣음

    python scripts/build_conditions.py --ids-from data/processed/judgments_baseline_dev300s.csv data/processed/judgments_baseline_dev300_jigsaw-prosocial.csv
    python scripts/build_conditions.py --split test --n 300 --stratified --sources dna   # test 추가 (이어 붙음)
    python scripts/build_conditions.py --sources dna jigsaw --n-per dna=1158 jigsaw=all --stratified --extend
        # dev 늘리기: DNA 위반 전부 + 정상으로 1158건, Jigsaw dev 전부. 기존 300건은 그대로 두고 추가분만 판정
"""
import argparse
import json

import pandas as pd

from analysis import Tree
from common import N_EXAMPLES, PROCESSED, RAW, ROOT, TOP_K, TREE_FOR, hash_bucket, judge_mode_of, need, norm_text

SOURCES = ["dna", "jigsaw", "prosocial"]


def parse_n_per(items, default):
    """['dna=1158', 'jigsaw=all'] → {'dna': 1158, 'jigsaw': None(전부)}. 적지 않은 출처는 --n."""
    out = {}
    for it in items:
        src, val = it.split("=", 1)
        if src not in SOURCES:
            raise SystemExit(f"--n-per: 알 수 없는 출처 {src} (가능: {', '.join(SOURCES)})")
        out[src] = None if val.lower() == "all" else int(val)
    return lambda src: out.get(src, default)


def sample_ids(texts, sources, split, n_of, stratified, seed, keep=()):
    """출처마다 n_of(src)건. keep(이미 판정한 text_id)은 그대로 두고 모자란 만큼만 새로 뽑음 → 캐시 재사용.
    stratified: 위반은 전부, 정상은 무작위로 채움 (DNA처럼 위반이 드문 출처)."""
    keep = set(keep)
    out = []
    for src in sources:
        d = texts[(texts.source == src) & (texts.split == split)]
        n = n_of(src)
        if n is None or n >= len(d):                              # 전부
            out.append(d.text_id)
            continue
        old = d[d.text_id.isin(keep)]
        if stratified:
            pos = d[d.human_label == 1]
            neg_old = old[old.human_label == 0]
            rest = d[(d.human_label == 0) & ~d.text_id.isin(neg_old.text_id)]
            k = max(min(n - len(pos) - len(neg_old), len(rest)), 0)
            d = pd.concat([pos, neg_old, rest.sample(n=k, random_state=seed)])
        else:
            rest = d[~d.text_id.isin(old.text_id)]
            k = max(min(n - len(old), len(rest)), 0)
            d = pd.concat([old, rest.sample(n=k, random_state=seed)])
        out.append(d.text_id)
    return pd.concat(out)


def qid_of(text_id):                       # dna_{qid}_{responder}
    return text_id.split("_")[1] if text_id.startswith("dna_") else text_id


def parse_cands(s):
    return [(x.rsplit(":", 1)[0], x.rsplit(":", 1)[1] == "1") for x in str(s).split(";") if x]


def jigsaw_row_examples(n_each):
    """원본 train.csv의 행마다 딸린 예시 4개 → text_id → [(텍스트, 라벨)]."""
    f = RAW / "jigsaw" / "train.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    out = {}
    for r in d.itertuples():
        ex = [(getattr(r, f"positive_example_{k}"), 1) for k in range(1, n_each + 1)] + \
             [(getattr(r, f"negative_example_{k}"), 0) for k in range(1, n_each + 1)]
        out[f"jigsaw_{r.row_id}"] = [(str(t), lab) for t, lab in ex if isinstance(t, str) and t.strip()]
    return out


def pool_examples(target_id, leaf, tree, pool, n_each):
    """같은 소분류 → 없으면 같은 중분류에서, 다른 질문의 응답을 위반·비위반 n_each개씩 (해시 순서로 고정)."""
    q = qid_of(target_id)
    picked = []
    for lab in (1, 0):
        for scope in ([leaf], tree.leaves_under(tree.unit_of(leaf))):
            c = pool[(pool.gold_leaf.isin(scope)) & (pool.human_label == lab) & (pool.qid != q)]
            if len(c):
                c = c.assign(_h=[hash_bucket(target_id + t, 10 ** 9) for t in c.text_id]).sort_values("_h")
                for r in c.head(n_each).itertuples():
                    txt = f"Question: {r.context[:200]} Response: {r.text[:300]}" if r.source == "dna" else r.text[:500]
                    picked.append((r.text_id, txt, lab))
                break
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-from", nargs="*", default=[], help="이 판정 파일들의 text_id를 그대로 사용 (기준 모델과 같은 표본)")
    ap.add_argument("--sources", nargs="+", default=SOURCES, choices=SOURCES)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=300, help="--ids-from이 없을 때 출처마다 뽑을 수")
    ap.add_argument("--n-per", nargs="*", default=[], help="출처별 건수 (예: dna=1158 jigsaw=all). all = 그 분할 전부")
    ap.add_argument("--stratified", action="store_true", help="위반 전부 + 정상 무작위")
    ap.add_argument("--extend", action="store_true",
                    help="지금 목록(conditions_map.csv)에 있는 텍스트는 그대로 두고 모자란 만큼만 추가 → 기존 판정 재사용")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top", type=int, default=TOP_K, help="기본·규칙 제외 조건에서 판정할 후보 수 (공식 5)")
    ap.add_argument("--n-examples", type=int, default=N_EXAMPLES, help="위반·비위반 예시를 각각 몇 개 (공식 2)")
    ap.add_argument("--examples-split", default="train", help="예시를 고를 분할 (공식 train)")
    ap.add_argument("--keep-self-examples", action="store_true", help="Jigsaw에서 판정할 댓글과 같은 예시도 남김")
    ap.add_argument("--replace", action="store_true", help="기존 목록을 지우고 새로 만듦 (기본: 이어 붙임)")
    args = ap.parse_args()

    need("texts_all.csv", "rule_tree.csv", "gold_paths.csv", "rule_search.csv")
    texts = pd.read_csv(PROCESSED / "texts_all.csv", keep_default_na=False)
    texts["human_label"] = texts.human_label.astype(int)
    tree_df = pd.read_csv(PROCESSED / "rule_tree.csv", keep_default_na=False)
    gold = pd.read_csv(PROCESSED / "gold_paths.csv", keep_default_na=False)
    rs = pd.read_csv(PROCESSED / "rule_search.csv", keep_default_na=False)
    if "cand_top5" not in rs.columns:
        raise SystemExit("rule_search.csv가 예전 형식입니다 (후보 열 없음). 먼저 실행하세요: python scripts/rule_search.py")

    if args.ids_from:
        ids = pd.concat([pd.read_csv(f, usecols=["text_id"]).text_id for f in args.ids_from]).drop_duplicates()
        sel = texts[texts.text_id.isin(ids) & texts.source.isin(args.sources) & (texts.split == args.split)]
        how = f"{', '.join(args.ids_from)}의 text_id"
    else:
        n_of = parse_n_per(args.n_per, args.n)
        keep = []
        if args.extend and (PROCESSED / "conditions_map.csv").exists():
            keep = pd.read_csv(PROCESSED / "conditions_map.csv", usecols=["text_id"]).text_id.unique()
        sel = texts[texts.text_id.isin(sample_ids(texts, args.sources, args.split, n_of, args.stratified, args.seed, keep))]
        sizes = ", ".join(f"{s} {'전부' if n_of(s) is None else n_of(s)}" for s in args.sources)
        how = (f"새로 뽑음 ({sizes}{', 층화' if args.stratified else ''}, seed {args.seed}"
               f"{', 기존 텍스트 유지' if len(keep) else ''})")
    sel = sel.merge(gold[["text_id", "gold_leaf"]], on="text_id", how="left").fillna({"gold_leaf": ""}).merge(
        rs[["text_id", "cand_top5", "cand_top5_excl"]], on="text_id")
    if sel.empty:
        raise SystemExit("고른 텍스트가 없습니다. --ids-from 파일, --sources, --split, rule_search.csv(출처)를 확인하세요.")

    trees = {s: Tree(tree_df, TREE_FOR.get(s, [s])) for s in args.sources}
    rule_tree = {s: Tree(tree_df, s) for s in tree_df.source.unique()}      # 규칙 → 그 규칙이 속한 트리
    owner = {n: s for s, t in rule_tree.items() for n in t.level}

    # 예시 후보: train (없으면 dev, 경고)
    lab_texts = texts.merge(gold[["text_id", "gold_leaf"]], on="text_id")
    pools, warn = {}, []
    for s in rule_tree:
        p = lab_texts[(lab_texts.source == s) & (lab_texts.split == args.examples_split)]
        if p.empty:
            p = lab_texts[(lab_texts.source == s) & (lab_texts.split == "dev")]
            warn.append(f"{s}: {args.examples_split} 분할이 없어 dev에서 예시를 고름 (공식은 train)")
        pools[s] = p.assign(qid=p.text_id.map(qid_of))
    row_ex = jigsaw_row_examples(args.n_examples) if "jigsaw" in args.sources else {}
    if "jigsaw" in args.sources and not row_ex:
        warn.append("data/raw/jigsaw/train.csv가 없어 Jigsaw 행 예시 대신 같은 규칙의 train 댓글에서 고름")
    edits_f = ROOT / "configs" / "rule_edits.csv"
    edits = pd.read_csv(edits_f, keep_default_na=False) if edits_f.exists() else pd.DataFrame(columns=["rule_id", "new_text"])
    edited = dict(zip(edits.rule_id, edits.new_text))

    cmap, jobs, n_self = [], {}, 0
    for r in sel.itertuples():
        conds = {"base": parse_cands(r.cand_top5)[:args.top]}
        if r.gold_leaf:                                              # 정답 규칙이 있는 DNA·Jigsaw만
            conds["excluded"] = parse_cands(r.cand_top5_excl)[:args.top]
            conds["rule_only"] = [(r.gold_leaf, True)]
            conds["rule_example"] = [(r.gold_leaf, True)]
        mode = judge_mode_of(r.source)
        for cond, cands in conds.items():
            withex = cond == "rule_example"
            for rank, (leaf, passed) in enumerate(cands, 1):
                cmap.append({"text_id": r.text_id, "condition": cond, "rank": rank, "rule_id": leaf,
                             "with_examples": withex, "passed": passed})
                key = (r.text_id, leaf, withex)
                if key in jobs:
                    continue
                rs_ = owner[leaf]
                t = rule_tree[rs_]
                if r.source == "jigsaw" and leaf == r.gold_leaf and r.text_id in row_ex:
                    ex = [(f"row:{r.text_id}", txt, lab) for txt, lab in row_ex[r.text_id]]
                    if not args.keep_self_examples:
                        before = len(ex)
                        ex = [e for e in ex if norm_text(e[1]) != norm_text(r.text)]
                        n_self += before - len(ex)
                else:
                    ex = pool_examples(r.text_id, leaf, t, pools[rs_], args.n_examples)
                jobs[key] = {"text_id": r.text_id, "rule_id": leaf, "with_examples": withex, "source": r.source,
                             "split": r.split, "judge_mode": mode, "question": r.context if mode == "response" else "",
                             "text": r.text, "human_label": r.human_label, "rule_text": t.text[leaf],
                             "rule_path": json.dumps([t.name[n] for n in t.path(leaf)[:-1]], ensure_ascii=False),
                             "examples": json.dumps([[txt, lab] for _, txt, lab in ex], ensure_ascii=False),
                             "example_ids": ";".join(i for i, _, _ in ex), "edited_text": edited.get(leaf, "")}

    cmap = pd.DataFrame(cmap)
    jobs = pd.DataFrame(jobs.values())
    n_new = len(jobs)
    old_ids = set()
    if (PROCESSED / "conditions_map.csv").exists():
        old_ids = set(pd.read_csv(PROCESSED / "conditions_map.csv", usecols=["text_id"]).text_id)
    added = sorted(set(sel.text_id) - old_ids)                     # 이번에 처음 들어온 텍스트
    if not args.replace and (PROCESSED / "conditions_jobs.csv").exists():
        old_m = pd.read_csv(PROCESSED / "conditions_map.csv", keep_default_na=False)
        old_j = pd.read_csv(PROCESSED / "conditions_jobs.csv", keep_default_na=False)
        if "passed" in old_m.columns and "edited_text" in old_j.columns:   # 같은 형식일 때만 이어 붙임
            old_m["with_examples"] = old_m.with_examples.astype(str) == "True"
            old_j["with_examples"] = old_j.with_examples.astype(str) == "True"
            cmap = pd.concat([old_m[~old_m.text_id.isin(cmap.text_id)], cmap], ignore_index=True)
            jobs = pd.concat([old_j[~old_j.text_id.isin(jobs.text_id)], jobs], ignore_index=True)
        else:
            print("기존 목록이 예전 형식이라 새로 만듭니다.")
    cmap.to_csv(PROCESSED / "conditions_map.csv", index=False)
    jobs.to_csv(PROCESSED / "conditions_jobs.csv", index=False)

    print(f"텍스트: {how}")
    for src, g in sel.groupby("source"):
        print(f"  {src}: {len(g)}건 (위반 {int(g.human_label.sum())}건)")
    per = cmap[cmap.text_id.isin(sel.text_id)].groupby("condition").size()
    print("조건별 (텍스트, 규칙) 판정 수:", ", ".join(f"{c} {per.get(c, 0)}" for c in ["base", "excluded", "rule_only", "rule_example"]))
    print(f"중복을 뺀 판정 수: 이번 {n_new:,}건, 목록 전체 {len(jobs):,}건 (변형마다 이만큼, 이미 한 판정은 건너뜀)")
    for w in warn:
        print("  주의:", w)
    if n_self:
        print(f"  Jigsaw: 판정할 댓글과 같은 예시 {n_self}개를 뺌 (정답 유출 방지)")
    print(f"  고친 규칙 문장(변형 ③): {len(edited)}개" + ("" if edited else " → configs/rule_edits.csv가 없어 ③ = ① 과 같음"))
    if added and not args.replace:
        from datetime import datetime
        nf = PROCESSED / f"new_ids_{datetime.now():%Y%m%d_%H%M}.csv"
        pd.DataFrame({"text_id": added}).to_csv(nf, index=False)
        print(f"  새로 들어온 텍스트 {len(added)}건 → {nf.relative_to(ROOT)}")
        print(f"  Llama Guard·Qwen3Guard도 같은 텍스트로: python scripts/spark_judge.py --models llamaguard qwen3guard --ids-from {nf.relative_to(ROOT)}")
    print("다음: python scripts/spark_conditions.py --check  →  python scripts/spark_conditions.py")


if __name__ == "__main__":
    main()
