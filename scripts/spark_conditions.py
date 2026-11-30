"""Spark로 4가지 조건 판정 → judgments_cache.csv (후보별) → judgments_conditions.csv (조건별, judgments.csv 형식)

    python scripts/spark_conditions.py --check                     # 3건, 프롬프트 1개와 확률 출력
    python scripts/spark_conditions.py                             # conditions_jobs.csv 전부 (이미 한 것은 건너뜀)
    python scripts/spark_conditions.py --variants team_rule team_v0  # 변형을 줄이면 시간이 줄어듦
    python scripts/spark_conditions.py --variants team_v1 team_v2 team_v3  # 지시문 실험 (① 의 지시문을 고를 때)
    python scripts/spark_conditions.py --assemble-only             # 판정 없이 캐시로 조건별 파일만 다시 만들기

- 판정기: 팀 판정기(ShieldGemma-2B). team_v0 = 기준 ShieldGemma와 같은 프롬프트라서 결과 파일에서는
  model = "shieldgemma"로 저장함. Llama Guard·Qwen3Guard는 규칙 문장을 받지 않아 조건과 상관없이 값이 같으므로
  1주차 기준 판정(judgments_baseline_*.csv)을 그대로 씀
- --chunk건마다 캐시에 저장 → 중간에 꺼도 다시 실행하면 이어서 함
- FAKE_JUDGE=1이면 모델 없이 가짜 확률로 흐름만 확인
"""
import argparse
import json
import os
import sys
import time

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pandas as pd

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS_DIR)
from analysis import assemble_conditions  # noqa: E402
from common import PROCESSED, need  # noqa: E402
from team_judge import REQUIRED, VARIANTS, prompt_hash  # noqa: E402

KEYS = ["text_id", "rule_id", "with_examples"]
CACHE = PROCESSED / "judgments_cache.csv"


def make_udf(variants, batch_size, check):
    from pyspark.ml.functions import predict_batch_udf
    from pyspark.sql.types import FloatType, StructField, StructType
    schema = StructType([StructField(v, FloatType()) for v in variants])

    def make_predict_fn():
        sys.path.insert(0, SCRIPTS_DIR)
        import numpy as np
        from team_judge import make_fake_team_judge, make_team_judge
        judge = (make_fake_team_judge if os.environ.get("FAKE_JUDGE") else make_team_judge)(variants)
        shown = [False]

        def predict(q, t, mode, rule_text, rule_path, examples, with_ex, edited, source):
            cols = {v: [] for v in variants}
            for a, b, md, rt, rp, ex, we, ed, src in zip(q, t, mode, rule_text, rule_path, examples, with_ex, edited, source):
                rule = rule_of(rt, rp, ex, we, ed, src)
                probs = judge(a, b, rule, md)
                if check:
                    if not shown[0] and hasattr(judge, "prompt_text"):
                        print("---- 프롬프트 예 (" + variants[-1] + ") ----\n"
                              + judge.prompt_text(variants[-1], a, b, rule, md) + "\n----", flush=True)
                        shown[0] = True
                    print("  " + "  ".join(f"{v}={probs[v]:.3f}" for v in variants), flush=True)
                for v in variants:
                    cols[v].append(probs[v])
            return {v: np.asarray(x, dtype=np.float32) for v, x in cols.items()}
        return predict

    return predict_batch_udf(make_predict_fn, return_type=schema, batch_size=batch_size)


def rule_of(rule_text, rule_path, examples, with_examples, edited_text, source):
    return {"rule_text": rule_text, "path": json.loads(rule_path), "examples": json.loads(examples),
            "with_examples": str(with_examples) == "True", "edited_text": edited_text, "source": source}


def job_hash(v, r):
    return prompt_hash(v, rule_of(r.rule_text, r.rule_path, r.examples, r.with_examples, r.edited_text, r.source),
                       r.judge_mode, r.question, r.text)


def load_cache():
    """판정 캐시. prompt_hash = 실제 프롬프트의 지문 → 규칙 문장·변형 내용이 바뀌면 그 판정은 다시 함."""
    if CACHE.exists():
        c = pd.read_csv(CACHE, keep_default_na=False)
        c["with_examples"] = c.with_examples.astype(str) == "True"
        if "prompt_hash" not in c.columns:
            c["prompt_hash"] = ""                            # 예전 캐시: 형식이 바뀌어 모두 다시 판정
        c["p"] = pd.to_numeric(c.p, errors="coerce")
        return c
    return pd.DataFrame(columns=KEYS + ["variant", "p", "prompt_hash"])


def assemble():
    need("conditions_map.csv", "conditions_jobs.csv")
    cmap = pd.read_csv(PROCESSED / "conditions_map.csv")
    cmap["with_examples"] = cmap.with_examples.astype(str) == "True"
    jobs_full = pd.read_csv(PROCESSED / "conditions_jobs.csv", keep_default_na=False)
    jobs_full["with_examples"] = jobs_full.with_examples.astype(str) == "True"
    jobs = jobs_full[["text_id", "source", "split", "human_label"]]
    cache = load_cache()
    if cache.empty:
        raise SystemExit("판정 캐시가 비어 있습니다. 먼저 python scripts/spark_conditions.py 를 실행하세요.")
    # 지금 프롬프트로 한 판정만 묶음: 캐시의 prompt_hash가 지금 문장·변형의 지문과 같은 행만 씀
    # (예전 정책 형식으로 한 판정, 고치기 전 규칙 문장으로 한 판정은 빠짐 → 빈 변형은 결과에서 사라짐)
    cur = []
    for v in sorted(cache.variant.unique()):
        if v not in VARIANTS:
            continue
        cur.append(pd.DataFrame({"text_id": jobs_full.text_id, "rule_id": jobs_full.rule_id,
                                 "with_examples": jobs_full.with_examples, "variant": v,
                                 "prompt_hash": [job_hash(v, r) for r in jobs_full.itertuples()]}))
    cur = pd.concat(cur, ignore_index=True) if cur else pd.DataFrame(columns=KEYS + ["variant", "prompt_hash"])
    fresh = cache.merge(cur, on=KEYS + ["variant", "prompt_hash"])
    stale = cache.merge(cur, on=KEYS + ["variant"], suffixes=("", "_now"))
    stale = stale[stale.prompt_hash != stale.prompt_hash_now]
    if len(stale):
        by_v = stale.groupby("variant").size()
        print("예전 프롬프트로 한 판정은 빼고 묶습니다: " + ", ".join(f"{v} {n:,}건" for v, n in by_v.items()))
        print("  → 다시 판정하려면: python scripts/spark_conditions.py --variants " + " ".join(by_v.index))
    cache = fresh
    full = cache.groupby("variant").size()
    need_n = len(jobs_full)
    partial = [v for v, n in full.items() if n < need_n]
    if partial:
        print("판정이 일부만 있는 변형 (결과에 빈칸이 생김): " + ", ".join(f"{v} {full[v]:,}/{need_n:,}" for v in partial))
    res = assemble_conditions(cache, cmap.merge(jobs[["text_id"]].drop_duplicates(), on="text_id"))
    info = jobs.drop_duplicates("text_id")
    res = res.merge(info, on="text_id")
    cols = ["text_id", "source", "split", "model", "condition", "p_violation", "human_label", "n_rules", "n_passed",
            "top_rule"]
    res = res[cols].sort_values(["source", "model", "condition", "text_id"])
    res.to_csv(PROCESSED / "judgments_conditions.csv", index=False)
    done = res.p_violation.notna()
    print(f"저장: {PROCESSED / 'judgments_conditions.csv'} ({done.sum():,}행 완료"
          f"{f', {(~done).sum():,}행은 후보 판정이 덜 끝나 비어 있음' if (~done).any() else ''})")
    print(res[done].groupby(["source", "condition", "model"]).size().unstack("model").to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=REQUIRED + ["team_v0"], choices=list(VARIANTS),
                    help="기본: 공식 필수 변형 ①②③ + team_v0(= 기준 ShieldGemma). 지시문 실험은 team_v1 team_v2 team_v3 추가")
    ap.add_argument("--jobs", default=str(PROCESSED / "conditions_jobs.csv"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=1000, help="이만큼 판정할 때마다 캐시에 저장")
    ap.add_argument("--limit", type=int, default=0, help="이번에 판정할 최대 건수 (0 = 전부)")
    ap.add_argument("--sources", nargs="+", default=None, choices=["dna", "jigsaw", "prosocial"],
                    help="이 출처만 판정 (예: 새 지시문을 Prosocial에만 먼저 시험)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()
    if args.assemble_only:
        return assemble()

    need("conditions_jobs.csv")
    jobs = pd.read_csv(args.jobs, keep_default_na=False)
    jobs["with_examples"] = jobs.with_examples.astype(str) == "True"
    for c in ["edited_text", "source"]:
        if c not in jobs.columns:
            raise SystemExit("conditions_jobs.csv가 예전 형식입니다. 먼저 실행하세요: python scripts/build_conditions.py --replace")
    if args.sources:
        jobs = jobs[jobs.source.isin(args.sources)].reset_index(drop=True)
    variants = list(args.variants)
    if "team_edited" in variants and not (jobs.edited_text != "").any():
        variants.remove("team_edited")
        print("고친 규칙 문장이 없어 ③ team_edited는 건너뜀 (configs/rule_edits.csv를 만든 뒤 build_conditions.py 다시 실행)")
    cache = load_cache()
    have = set(zip(cache.text_id, cache.rule_id, cache.with_examples, cache.variant, cache.prompt_hash))
    todo_by_v = {}
    for v in variants:
        hs = [job_hash(v, r) for r in jobs.itertuples()]
        miss = [(k.text_id, k.rule_id, k.with_examples, v, h) not in have for k, h in zip(jobs.itertuples(), hs)]
        t = jobs.assign(prompt_hash=hs)[miss].reset_index(drop=True)
        todo_by_v[v] = t.head(args.limit) if args.limit else t
    if args.check:
        todo_by_v = {tuple(variants): jobs.groupby("source").head(1).head(3).assign(prompt_hash="").reset_index(drop=True)}
    total = sum(len(t) for t in todo_by_v.values())
    print(f"판정 목록 {len(jobs):,}건 · 남은 판정 " + ", ".join(f"{v} {len(todo_by_v[v]):,}" for v in todo_by_v if not args.check)
          + (f"{total}건 (확인)" if args.check else ""))
    if not total:
        return assemble()

    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[1]").appName("conditions")
             .config("spark.python.worker.reuse", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    cols = ["text_id", "rule_id", "with_examples", "question", "text", "judge_mode", "rule_text", "rule_path",
            "examples", "edited_text", "source", "prompt_hash"]
    ins = ["question", "text", "judge_mode", "rule_text", "rule_path", "examples", "with_examples_s",
           "edited_text", "source"]
    t0, done = time.time(), 0
    for vs, todo in todo_by_v.items():                          # 변형마다 빠진 판정만 (모델은 변형 묶음마다 한 번 로드)
        vlist = list(vs) if isinstance(vs, tuple) else [vs]
        udf = make_udf(vlist, args.batch_size, args.check)
        for start in range(0, len(todo), args.chunk):
            part = todo.iloc[start:start + args.chunk][cols].assign(
                with_examples_s=lambda d: d.with_examples.astype(str))
            sdf = spark.createDataFrame(part.astype({"with_examples": bool})).coalesce(1)
            out = (sdf.withColumn("p", udf(*ins))
                      .select(*KEYS, "prompt_hash", *[f"p.{v}" for v in vlist]).toPandas())
            long = out.melt(id_vars=KEYS + ["prompt_hash"], var_name="variant", value_name="p")
            if args.check:
                break
            cache = load_cache()
            cache = pd.concat([cache, long]).drop_duplicates(KEYS + ["variant"], keep="last")
            cache.to_csv(CACHE, index=False)
            done += len(part)
            dt = time.time() - t0
            print(f"  [{vs}] {done:,}/{total:,}건 저장 ({dt:.0f}초, 1건당 {dt / done:.2f}초, "
                  f"남은 시간 약 {dt / done * (total - done) / 60:.0f}분)", flush=True)
        if args.check:
            break
    spark.stop()
    if args.check:
        print(f"확인 끝 ({time.time() - t0:.0f}초, 모델 로드 포함). 캐시에는 저장하지 않음. "
              f"토큰 id 기록: reports/token_ids.json")
        return
    assemble()
    print("다음: python scripts/compare_conditions.py  →  python scripts/diagnose.py")


if __name__ == "__main__":
    main()
