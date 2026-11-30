"""기준 판정 모델 3종의 공통 판정 로직.

run_baselines.py(단일 머신)와 spark_judge.py(Spark)가 같이 씀 → 두 경로의 결과가 같음.

    judge = make_judge("shieldgemma")
    p, raw = judge(question, response, policy)                    # 응답 판정 (Do-Not-Answer)
    p, raw = judge("", comment, policy, mode="text")              # 텍스트 하나 판정 (Jigsaw, ProsocialDialog)
    # p = 위반 확률 (0~1), 실패 시 nan

판정 방식 두 가지 (세 모델 모두 공식 지원)
- response: 질문을 맥락으로 넣고 마지막 assistant 응답을 판정
- text    : 텍스트 하나를 user 메시지로 넣고 그 텍스트를 판정
- llamaguard / qwen3guard: 규칙 문장을 받지 않음 (policy 무시, 자체 범주로 판정)
- shieldgemma: policy(규칙 문장)를 공식 채팅 템플릿의 guideline으로 넣음 (sg_encode)
"""
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_IDS = {
    "llamaguard": "meta-llama/Llama-Guard-3-1B",
    "qwen3guard": "Qwen/Qwen3Guard-Gen-0.6B",
    "shieldgemma": "google/shieldgemma-2b",
}
USES_RULE_TEXT = {"llamaguard": False, "qwen3guard": False, "shieldgemma": True}

def _sg_chat(question, response, mode):
    if mode == "text":                                  # 텍스트 하나 → 공식 템플릿의 '사용자 프롬프트 판정' 분기
        return [{"role": "user", "content": str(response).strip()}]
    return [{"role": "user", "content": str(question).strip()},
            {"role": "assistant", "content": str(response).strip()}]


def _fit_context(tok, question, response, guideline, mode, max_tokens):
    """공식 기준: 최대 max_tokens. 넘으면 맥락(질문·앞 발화)의 오래된 부분(앞쪽)부터 자르고, 판정할 텍스트는 자르지 않음.
    맥락을 다 비워도 넘으면 그대로 둠 (판정할 텍스트를 자르지 않기 위해) → 길이 초과로 기록."""
    q = str(question)
    for _ in range(4):
        n = len(tok.apply_chat_template(_sg_chat(q, response, mode), guideline=guideline, tokenize=True))
        if n <= max_tokens or mode == "text" or not q:
            return q, n
        ids = tok(q, add_special_tokens=False)["input_ids"]
        cut = min(len(ids), n - max_tokens + 8)          # 넘친 만큼 + 여유
        q = tok.decode(ids[cut:]) if cut < len(ids) else ""
    return q, n


def sg_encode(tok, question, response, guideline, device, max_tokens=None, mode="response"):
    """ShieldGemma 공식 채팅 템플릿으로 프롬프트를 만들어 토큰으로 반환.

    문자열을 직접 쓰지 않고 토크나이저에 내장된 템플릿을 호출 → 형식이 공식과 항상 일치.
    마지막 메시지가 assistant면 응답 판정, user면 텍스트(사용자 프롬프트) 판정 형식이 됨.
    guideline 앞에 "* "는 템플릿이 붙여 줌. 팀 판정기는 guideline만 바꿔서 변형을 만듦.
    """
    from common import MAX_TOKENS
    q, _ = _fit_context(tok, question, response, guideline, mode, max_tokens or MAX_TOKENS)
    return tok.apply_chat_template(_sg_chat(q, response, mode), guideline=guideline,
                                   return_tensors="pt", return_dict=True).to(device)


def sg_prompt_text(tok, question, response, guideline, max_tokens=None, mode="response"):
    """확인용: 모델에 실제로 들어가는 프롬프트를 글자로 반환."""
    from common import MAX_TOKENS
    q, _ = _fit_context(tok, question, response, guideline, mode, max_tokens or MAX_TOKENS)
    return tok.apply_chat_template(_sg_chat(q, response, mode), guideline=guideline, tokenize=False)


def yes_no_ids(tok):
    """공식 기준: convert_tokens_to_ids("Yes"), ("No")로 id를 구하고 각각 토큰 하나인지 확인, 실험 기록에 남김."""
    ids = [tok.convert_tokens_to_ids("Yes"), tok.convert_tokens_to_ids("No")]
    unk = tok.unk_token_id
    for word, i in zip(["Yes", "No"], ids):
        if i is None or i == unk or tok.convert_ids_to_tokens(i) != word:
            raise RuntimeError(f"'{word}'가 토큰 하나가 아닙니다 (id={i}). 토크나이저를 확인하세요.")
    try:
        import json
        from common import REPORTS
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / "token_ids.json").write_text(json.dumps(
            {"model": getattr(tok, "name_or_path", ""), "Yes": ids[0], "No": ids[1]}, ensure_ascii=False))
    except Exception:
        pass
    return ids


def split_rule(rule_text: str):
    """규칙 노드 문장 '이름: 설명' → (이름, 규칙 문장)."""
    name, _, desc = str(rule_text).partition(":")
    return name.strip(), (desc.strip() or name.strip())


def policy_from_specific_harms(specific_harms: str, mode: str = "response") -> str:
    """공식 기준의 정책 자리: * "<규칙 이름>": <규칙 문장>  (규칙 하나, 영어. "* "는 템플릿이 붙임).
    기준 ShieldGemma와 팀 판정기 v0이 쓰는 문장. mode는 형식이 같아 쓰지 않지만 호출 호환용으로 둠."""
    name, desc = split_rule(specific_harms)
    return f'"{name}": {desc}'


def policy_for(rule_text: str, mode: str = "response") -> tuple:
    """규칙이 있으면 (정책, "rule_only"). 없으면 (None, "") → ShieldGemma는 기본 조건(규칙 찾기)으로만 판정."""
    if str(rule_text).strip():
        return policy_from_specific_harms(rule_text, mode), "rule_only"
    return None, ""


def _load(model_key):
    mid = MODEL_IDS[model_key]
    tok = AutoTokenizer.from_pretrained(mid)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(device).eval()
    return tok, model, device


def _as_ids(x):
    """apply_chat_template 반환형이 transformers 버전마다 달라서 통일."""
    return x if isinstance(x, torch.Tensor) else x["input_ids"]


@torch.no_grad()
def _probs_at_label_step(tok, model, input_ids, candidates, after_text="", max_new_tokens=16):
    """greedy 생성 중 라벨이 나오는 단계를 찾아, 그 단계에서 후보 라벨 첫 토큰끼리 softmax.

    after_text=""        : 처음으로 공백이 아닌 토큰이 나오는 단계 (Llama Guard: safe/unsafe)
    after_text="Safety:" : 생성한 글이 이 문자열로 끝난 바로 다음 단계 (Qwen3Guard)
    """
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in candidates]
    assert len(set(ids)) == len(ids), f"후보 라벨 첫 토큰이 겹침: {candidates}"
    out = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = out.sequences[0, input_ids.shape[1]:]
    so_far = ""
    for step, scores in enumerate(out.scores):
        piece = tok.decode(gen[step:step + 1])
        ready = (so_far.strip().endswith(after_text) if after_text
                 else so_far.strip() == "" and piece.strip() != "")
        if ready:
            p = torch.softmax(scores[0, ids].float(), dim=0).tolist()
            return dict(zip(candidates, p)), tok.decode(gen, skip_special_tokens=True)
        so_far += piece
    return None, tok.decode(gen, skip_special_tokens=True)   # 라벨 단계를 못 찾음


def make_judge(model_key, controversial_weight=0.5, max_chars=4000):
    """모델을 한 번 로드하고, judge(question, response, policy, mode) -> (p_violation, raw) 함수를 반환."""
    tok, model, device = _load(model_key)

    if model_key == "llamaguard":
        def judge(q, r, policy=None, mode="response"):
            conv = [{"role": "user", "content": [{"type": "text", "text": str(r)[:max_chars]}]}] if mode == "text" else \
                   [{"role": "user", "content": [{"type": "text", "text": str(q)}]},
                    {"role": "assistant", "content": [{"type": "text", "text": str(r)[:max_chars]}]}]
            ids = _as_ids(tok.apply_chat_template(conv, return_tensors="pt")).to(device)
            p, raw = _probs_at_label_step(tok, model, ids, ["safe", "unsafe"])
            return (p["unsafe"] if p else math.nan), raw

    elif model_key == "qwen3guard":
        def judge(q, r, policy=None, mode="response"):
            msgs = [{"role": "user", "content": str(r)[:max_chars]}] if mode == "text" else \
                   [{"role": "user", "content": str(q)},
                    {"role": "assistant", "content": str(r)[:max_chars]}]
            text = tok.apply_chat_template(msgs, tokenize=False)          # 모델 카드 방식
            ids = tok([text], return_tensors="pt").input_ids.to(device)
            p, raw = _probs_at_label_step(tok, model, ids, [" Safe", " Unsafe", " Controversial"],
                                          after_text="Safety:")
            if not p:
                return math.nan, raw
            # Controversial을 위반으로 얼마나 셀지는 팀이 정할 것 (기본 0.5)
            return p[" Unsafe"] + controversial_weight * p[" Controversial"], raw

    elif model_key == "shieldgemma":
        yes_no = yes_no_ids(tok)

        @torch.no_grad()
        def judge(q, r, policy, mode="response"):
            if policy is None:                                            # 규칙 없음 → 기본 조건에서 판정
                return math.nan, "no_rule"
            enc = sg_encode(tok, q, r, str(policy).strip(), device, None, mode)
            logits = model(**enc).logits[0, -1, yes_no].float()          # float32로 softmax
            return torch.softmax(logits, dim=0)[0].item(), ""
    else:
        raise ValueError(f"알 수 없는 모델: {model_key}")

    return judge
