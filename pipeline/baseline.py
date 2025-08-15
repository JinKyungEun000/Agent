# rat_chain.py
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
import gc

# ======================
# 0) Config
# ======================
MODEL_ID = "openai/gpt-oss-20b"    # oos20b
PERSIST_DIR = "./chroma_ios"
COLLECTION  = "ios_cfg"
TOP_K = 5
MAX_NEW_TOKENS = 384
TEMPERATURE = 0.2
MAX_CHARS_PER_DOC = 2000           # 컨텍스트 문서 길이 제한

# (권장) TF32 허용으로 약간의 속도 이득
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ======================
# 1) Load LLM (HF)
# ======================
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
mdl = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    device_map={"": 0} if torch.cuda.is_available() else None,  # ★ GPU:0 고정
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)

gen = pipeline(
    "text-generation",
    model=mdl,
    tokenizer=tok,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_p=0.9,
    repetition_penalty=1.1,
    pad_token_id=tok.eos_token_id,
)
llm = HuggingFacePipeline(pipeline=gen)

# ======================
# 2) Load VectorDB (Chroma) + Embeddings
# ======================
# 인덱싱 때 쓴 임베딩과 동일한 모델명을 사용하세요.
emb = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-8B",
    model_kwargs={"device": "cuda:1" if (torch.cuda.is_available() and torch.cuda.device_count() > 1) else ("cuda" if torch.cuda.is_available() else "cpu")},
)
vectordb = Chroma(
    collection_name=COLLECTION,
    persist_directory=PERSIST_DIR,
    embedding_function=emb,  # ★ 질의 임베딩 계산용 (GPU:1/CPU)
)
retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})

# ======================
# 3) Prompt templates
# ======================
SYS_POLICY = (
    "You are a precise network assistant. Obey strictly:\n"
    "- Ground every claim in the given context when present.\n"
    "- If the context lacks needed facts, say you don't know.\n"
    "- Keep steps concise and executable."
)

# 3-1) Plan (zero-shot CoT)
plan_prompt = ChatPromptTemplate.from_messages([
    ("system", SYS_POLICY),
    ("user",
     "Task:\n{task}\n\n"
     "Produce ONLY a numbered step-by-step plan as:\n"
     "1. ...\n2. ...\n3. ...\n"
     "- Each step must be ONE short sentence.\n"
     "- Do NOT include any text before '1.' or after the last step.\n"
     "- Do NOT repeat system/developer messages.")
])

# 3-2) RAT revise — 단계 i만 컨텍스트로 수정
revise_prompt = ChatPromptTemplate.from_messages([
    ("system", SYS_POLICY),
    ("user",
     "Task:\n{task}\n\n"
     "Previous revised steps (if any):\n{prev_steps}\n\n"
     "Current step to revise:\n{current_step}\n\n"
     "Retrieved context (top-k):\n{context}\n\n"
     "Revise ONLY the current step to be factually correct and actionable using the context. "
     "If context is irrelevant or insufficient, return the original step unchanged and add '(uncertain)'. "
     "Output only the revised single-sentence step, no numbering.")
])

# 3-3) Final answer — 수정된 전체 단계들을 근거로 최종 답 생성
final_prompt = ChatPromptTemplate.from_messages([
    ("system", SYS_POLICY),
    ("user",
     "Task:\n{task}\n\n"
     "Follow this revised step-by-step plan:\n{revised_steps}\n\n"
     "Now produce the final answer.")
])

# ======================
# 4) Utilities
# ======================
def keep_numbered_block(text: str) -> str:
    """첫 '1.'부터 시작하는 번호 목록만 남기고 나머지 제거."""
    m = re.search(r"(?m)^\s*1\.\s", text)
    if not m:
        return text.strip()
    return text[m.start():].strip()

def call_llm(prompt: ChatPromptTemplate, **kwargs) -> str:
    msgs = prompt.format_messages(**kwargs)
    text = tok.apply_chat_template(
        [{"role": m.type, "content": m.content} for m in msgs],
        tokenize=False, add_generation_prompt=True
    )
    out = llm.invoke(text)  # HuggingFacePipeline → str
    return out.strip()

def parse_numbered_steps(text: str) -> List[str]:
    lines = [l.strip() for l in text.splitlines() if re.match(r"^\d+\.\s", l.strip())]
    if not lines:
        lines = [l.strip("- ").strip() for l in text.splitlines() if l.strip()]
    steps = [re.sub(r"^\d+\.\s*", "", l) for l in lines if l]
    return [s for s in steps if s]

def docs_to_context(docs: List[Document]) -> Tuple[str, List[Tuple[int, Dict[str, Any]]]]:
    blocks, traces = [], []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        blocks.append(f"[{i}] {src}\n{d.page_content}")
        traces.append((i, d.metadata))
    return "\n\n".join(blocks), traces

def rat_retrieve(task: str, prev_revised: List[str], current_step: str, k: int = TOP_K) -> List[Document]:
    # ToQuery(I, T*_{1:i-1}, T_i)
    query = f"Task: {task}\nPrev: {' | '.join(prev_revised) if prev_revised else '(none)'}\nNow: {current_step}"
    return retriever.invoke(query)  # 최신 권장 API

def keep_single_sentence(text: str) -> str:
    s = text.strip().split("\n")[0].strip()
    s = re.sub(r"^\s*(\d+\.|-|\*)\s*", "", s)  # 번호/기호 제거
    return s

# 컨텍스트 최적화: 중복 소스 제거 + 길이 제한
def dedupe_and_truncate(docs: List[Document], max_chars: int = MAX_CHARS_PER_DOC) -> List[Document]:
    seen = set()
    pruned: List[Document] = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        if src in seen:
            continue
        seen.add(src)
        if isinstance(d.page_content, str) and len(d.page_content) > max_chars:
            d.page_content = d.page_content[:max_chars] + " ..."
        pruned.append(d)
    return pruned

@dataclass
class RATResult:
    plan_steps: List[str]
    revised_steps: List[str]
    evidence: List[List[Tuple[int, Dict[str, Any]]]]  # per-step traces
    final_answer: str

# ======================
# 5) RAT main
# ======================
def run_rat(task: str) -> RATResult:
    # Step 0) Plan
    plan_text = call_llm(plan_prompt, task=task)
    plan_text = keep_numbered_block(plan_text)
    plan_steps = parse_numbered_steps(plan_text)
    if not plan_steps:
        raise RuntimeError("Failed to extract plan steps from LLM.")

    revised: List[str] = []
    step_evidences: List[List[Tuple[int, Dict[str, Any]]]] = []

    # Steps 1..n
    for i, step in enumerate(plan_steps, 1):
        # 1) 검색
        docs = rat_retrieve(task, revised, step, TOP_K)

        # 2) 컨텍스트 없으면 불확실 처리
        if not docs:
            revised_step = keep_single_sentence(f"{step} (uncertain)")
            revised.append(revised_step)
            step_evidences.append([])
            continue

        # 3) 중복 소스 제거 + 길이 제한
        docs = dedupe_and_truncate(docs, MAX_CHARS_PER_DOC)

        # 4) 컨텍스트 문자열/트레이스 생성
        context_str, traces = docs_to_context(docs)

        # 5) 해당 단계만 수정하도록 LLM 호출
        revised_step = call_llm(
            revise_prompt,
            task=task,
            prev_steps="\n".join(f"- {s}" for s in revised) if revised else "(none)",
            current_step=step,
            context=context_str if context_str else "(no relevant context)"
        ).strip()

        # 6) 한 문장만 유지 + 비어 있으면 불확실 처리
        revised_step = keep_single_sentence(revised_step)
        if not revised_step:
            revised_step = keep_single_sentence(f"{step} (uncertain)")

        revised.append(revised_step)
        step_evidences.append(traces)

    # Final answer
    final = call_llm(
        final_prompt,
        task=task,
        revised_steps="\n".join(f"{i}. {s}" for i, s in enumerate(revised, 1))
    )

    return RATResult(
        plan_steps=plan_steps,
        revised_steps=revised,
        evidence=step_evidences,
        final_answer=final
    )

# ======================
# 6) Example
# ======================
if __name__ == "__main__":
    q = "BGP neighbor 192.168.1.10의 설정과 정책 상태를 점검하고 필요한 XR/IOS CLI 경로를 제시해줘."
    result = run_rat(q)

    print("=== PLAN (clean) ===")
    for i, s in enumerate(result.plan_steps, 1):
        print(f"{i}. {s}")

    print("\n=== REVISED (per step) ===")
    for i, s in enumerate(result.revised_steps, 1):
        print(f"{i}. {s}")

    print("\n=== ANSWER ===\n", result.final_answer)

    # 증거를 중복 없이 요약 출력
    seen = set()
    flat_sources = []
    for traces in result.evidence:
        for idx, meta in traces:
            src = meta.get("source", "unknown")
            if src not in seen:
                seen.add(src)
                flat_sources.append(src)

    print("\n=== SOURCES (unique) ===")
    for s in flat_sources:
        print("-", s)

    gc.collect()
    torch.cuda.empty_cache()
