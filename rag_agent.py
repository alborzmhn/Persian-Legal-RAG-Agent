# ----------------------
# library
# ----------------------
import os
import json
import time
from typing import TypedDict, List, Dict, Any, Callable, Optional
import lancedb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from langgraph.graph import StateGraph, END

# ----------------------
# Configuration
# ----------------------
TXT_DIR = "/content/drive/MyDrive/NLP_HW5_Q1/CA5-ocr-texts"
DB_DIR = "/content/drive/MyDrive/NLP_HW5_Q1/lancedb"

EMBED_MODEL = "intfloat/multilingual-e5-large"
TOP_K_RETRIEVE = 10
TOP_K_RERANK = 2
MIN_RERANK_SCORE = 6

# ----------------------
# Environment variables
# ----------------------
os.environ["OPENAI_API_BASE"] = "https://api.avalai.ir/v1"
os.environ["OPENAI_API_KEY"] = "aa-FM4uKJce9r2QG0EeIBnJohbZc2lJnzdpBxYAoAabI6OdOyVB"

# ----------------------
# Clients
# ----------------------
embedder = SentenceTransformer(EMBED_MODEL)

db = lancedb.connect(DB_DIR)
table = db.open_table("rag_pages")

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_API_BASE"]
)

# ----------------------
# LLM helper
# ----------------------
def call_llm(system_prompt: str, user_prompt: str, model="gpt-4o-mini") -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()

# =====================================================
# Agent State
# =====================================================
class AgentState(TypedDict, total=False):
    query: str
    rewritten_query: str
    intent: str
    metadata_filter: Dict[str, Any]
    retrieved_docs: List[Dict[str, Any]]
    reranked_docs: List[Dict[str, Any]]
    final_answer: str
    direct_answer: str
    should_retry: bool
    retry_count: int
    timings: Dict[str, float]
    debug_logs: List[str]

# =====================================================
# Utility
# =====================================================
def timed_node(name: str):
    def decorator(fn: Callable[[AgentState], AgentState]):
        def wrapper(state: AgentState) -> AgentState:
            start = time.time()
            out = fn(state)
            out.setdefault("timings", {})[name] = time.time() - start
            return out
        return wrapper
    return decorator

# =====================================================
# Nodes
# =====================================================
@timed_node("rewrite_query")
def rewrite_query_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])

    query = state.get("query", "").strip()

    if not query:
        return {**state, "rewritten_query": "", "debug_logs": debug_logs}

    system_prompt = (
        "Rewrite the user question to be explicit, unambiguous, and suitable for "
        "information retrieval. Keep the meaning. Output Persian only."
    )

    rewritten = call_llm(system_prompt, query)
    rewritten = rewritten.strip() or query

    debug_logs.append(f"rewrite_query: original='{query}'")
    debug_logs.append(f"rewrite_query: rewritten='{rewritten}'")

    return {**state, 
            "rewritten_query": rewritten,
            "debug_logs": debug_logs
    }

import json

@timed_node("classify_intent")
def classify_intent_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])

    q = state.get("query", "")

    system_prompt = (
        "Classify the input into exactly one category.\n"
        "Categories: Greeting, Abusive, LawQuestion\n"
        "Return ONLY JSON: {\"intent\": \"...\"}"
    )

    raw = call_llm(system_prompt, q)
    intent = "LawQuestion"

    try:
        parsed = json.loads(raw)
        if parsed.get("intent") in {"Greeting", "Abusive", "LawQuestion"}:
            intent = parsed["intent"]
    except json.JSONDecodeError:
        pass

    direct_answer = ""
    if intent == "Greeting":
        direct_answer = "سلام! چطور می‌توانم کمکتان کنم؟"
    elif intent == "Abusive":
        direct_answer = "من برای کمک طراحی شده‌ام و وارد گفت‌وگوی تنش‌زا نمی‌شوم."

    return {
        **state,
        "intent": intent,
        "direct_answer": direct_answer,
        "debug_logs": debug_logs
    }

@timed_node("greeting")
def greeting_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])
    return {**state, "final_answer": state.get("direct_answer", ""), "debug_logs": debug_logs}


@timed_node("abusive")
def abusive_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])
    return {**state, "final_answer": state.get("direct_answer", ""), "debug_logs": debug_logs}


system_prompt = (
    "You extract metadata for Persian legal document retrieval.\n\n"
    "You may extract:\n"
    "- document_name (ONLY from the allowed list)\n"
    "- madde_number (article number, integer)\n"
    "- fasl_number (chapter number, integer)\n\n"
    "Rules:\n"
    "- If the question explicitly mentions the name of a law from the allowed list,\n"
    "  you MUST set document_name to that law.\n"
    "- If the law name is NOT explicitly mentioned, set document_name to null.\n"
    "- Set madde_number ONLY if an explicit article number is written as a number\n"
    "  (e.g., \"ماده ۹\" or \"ماده 15\").\n"
    "- If the madde_number is NOT explicitly mentioned, set it to null.\n"
    "- Set fasl_number ONLY if an explicit chapter number is written as a number\n"
    "  (e.g., \"فصل ۳\" or \"فصل 10\").\n"
    "- If the fasl_number is NOT explicitly mentioned, set it to null.\n"
    "- Do NOT guess numbers.\n\n"
    "Allowed document_name values:\n"
    "- قانون كار\n"
    "- قانون تأمين اجتماعي\n"
    "- قانون ثبت اسناد و املاك\n"
    "- قانون ماليات بر ارزش افزوده\n"
    "- قانون مبارزه با قاچاق كالا و ارز\n"
    "- قانون روابط موجر و مستأجر\n"
    "- قانون صدور چك\n\n"
    "Return ONLY valid JSON:\n"
    "{\n"
    '  "document_name": string | null,\n'
    '  "madde_number": number | null,\n'
    '  "fasl_number": number | null\n'
    "}"
)

ALLOWED_DOCUMENTS = [
    "قانون كار",
    "قانون تأمين اجتماعي",
    "قانون ثبت اسناد و املاك",
    "قانون ماليات بر ارزش افزوده",
    "قانون روابط موجر و مستأجر",
    "قانون مبارزه با قاچاق كالا و ارز",
    "قانون صدور چك",
]

@timed_node("extract_metadata")
def extract_metadata_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])
    rewritten = state.get("rewritten_query", "").strip()

    metadata_filter = {
        "document_name": None,
        "madde_number": None,
        "fasl_number": None,
    }

    if not rewritten:
        return {**state, "metadata_filter": metadata_filter, "debug_logs": debug_logs}

    raw = call_llm(system_prompt, rewritten)

    try:
        parsed = json.loads(raw)

        doc = parsed.get("document_name")
        if doc in ALLOWED_DOCUMENTS:
            metadata_filter["document_name"] = doc

        madde = parsed.get("madde_number")
        if isinstance(madde, int):
            metadata_filter["madde_number"] = madde

        fasl = parsed.get("fasl_number")
        if isinstance(fasl, int):
            metadata_filter["fasl_number"] = fasl

    except json.JSONDecodeError:
        pass

    debug_logs.append(
        f"metafilter: doc={metadata_filter['document_name']}, "
        f"madde={metadata_filter['madde_number']}, "
        f"fasl={metadata_filter['fasl_number']}"
    )

    return {**state, "metadata_filter": metadata_filter, "debug_logs": debug_logs}
    
    
@timed_node("context_retrieve")
def context_retrieve_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])

    rewritten = state.get("rewritten_query", "").strip()
    metadata = state.get("metadata_filter", {})
    k = 10

    if not rewritten:
        return {**state, "retrieved_docs": [], "debug_logs": debug_logs}

    # embed query
    q_vec = embedder.encode("query: " + rewritten).tolist()

    search = table.search(q_vec)

    # apply metadata filters
    filters = []

    doc_name = metadata.get("document_name")
    if doc_name:
        filters.append(f"document_name == '{doc_name}'")

    madde = metadata.get("madde_number")
    if madde is not None:
        filters.append(f"madde_number == {madde}")

    fasl = metadata.get("fasl_number")
    if fasl is not None:
        filters.append(f"fasl_number == {fasl}")

    if filters:
        where_clause = " AND ".join(filters)
        search = search.where(where_clause)

        debug_logs.append(f"context_filter: {where_clause}")
    else:
        debug_logs.append("context_filter: none")

    docs = search.limit(k).to_list()

    return {
        **state,
        "retrieved_docs": docs,
        "debug_logs": debug_logs
    }


import json
from typing import Any, Dict, List, Tuple

def extract_json(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return ""

@timed_node("rerank")
def rerank_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])

    docs = state.get("retrieved_docs", [])
    query = state.get("rewritten_query", "").strip()
    retry_count = state.get("retry_count", 0)

    k = 2
    MIN_SCORE = 6

    # log retrieved docs
    debug_logs.append("rerank(score): retrieved_docs")
    for i, d in enumerate(docs):
        debug_logs.append(
            f"  [{i}] doc={d.get('document_name')}, "
            f"madde={d.get('madde_number')}, "
            f"fasl={d.get('fasl_number')}, "
            f"pages={d.get('page_numbers')}"
        )

    if not docs or not query:
        debug_logs.append("rerank(score): empty docs or query")
        return {
            **state,
            "reranked_docs": [],
            "should_retry": False,
            "debug_logs": debug_logs
        }

    # build contexts
    context_blocks = [
        f"[{i}] {d.get('text', '')}"
        for i, d in enumerate(docs)
    ]

    system_prompt = (
        "You are a relevance scorer for a legal RAG system.\n"
        "Given a question and multiple contexts, assign EACH context a relevance score from 1 to 10.\n\n"
        "Scoring rubric:\n"
        "10 = directly answers the question\n"
        "7-9 = strongly related, partial but useful\n"
        "4-6 = weakly related\n"
        "1-3 = irrelevant\n\n"
        "Rules:\n"
        "- Score ALL contexts.\n"
        "- Score must be INTEGER in [1..10].\n\n"
        "Output Format (STRICT):\n"
        "Return ONLY valid JSON. No markdown, no comments, no extra text.\n\n"
        "Example:\n"
        "{\n"
        "  \"scores\": [\n"
        "    {\"index\": 0, \"score\": 8},\n"
        "    {\"index\": 1, \"score\": 3}\n"
        "  ]\n"
        "}\n"
    )

    raw = call_llm(
        system_prompt,
        f"Question:\n{query}\n\nContexts:\n" + "\n\n".join(context_blocks)
    )

    scored: List[Tuple[int, int]] = [(i, 1) for i in range(len(docs))]

    try:
        cleaned = extract_json(raw)
        parsed = json.loads(cleaned)

        tmp: Dict[int, int] = {}

        for it in parsed.get("scores", []):
            if not isinstance(it, dict):
                continue
            idx = it.get("index")
            if isinstance(idx, int) and 0 <= idx < len(docs):
                tmp[idx] = max(1, min(10, (it.get("score", 1))))

        scored = [(i, tmp.get(i, 1)) for i in range(len(docs))]

    except json.JSONDecodeError:
        debug_logs.append("rerank: JSON parse failed so fallback scores=1")

    # sort by score 
    scored_sorted = sorted(scored, key=lambda x: (-x[1], x[0]))

    # select top-k
    selected = [(i, s) for i, s in scored_sorted if s >= MIN_SCORE][:k]

    selected_indices = [i for i, _ in selected]
    reranked_docs = [docs[i] for i in selected_indices]

    # debug logs
    debug_logs.append("rerank: scores per context")
    for i, s in scored:
        debug_logs.append(f"  [{i}] score={s}")

    debug_logs.append(
        f"rerank(score): k={k}, min_score={MIN_SCORE}, selected={selected}"
    )

    debug_logs.append("rerank(score): reranked_docs")
    for j, d in enumerate(reranked_docs):
        debug_logs.append(
            f"  [R{j}] doc={d.get('document_name')}, "
            f"madde={d.get('madde_number')}, "
            f"fasl={d.get('fasl_number')}, "
            f"pages={d.get('page_numbers')}"
        )

    should_retry = (len(selected_indices) == 0) and retry_count < 1
    if should_retry:
        debug_logs.append("rerank: selected empty and retry enabled")

    return {
        **state,
        "reranked_docs": reranked_docs,
        "should_retry": should_retry,
        "retry_count": retry_count + 1 if should_retry else retry_count,
        "debug_logs": debug_logs,
    }

def build_legal_context(docs):
    blocks = []
    for d in docs:
        header = (
            f"سند: {d.get('document_name')}\n"
            f"ماده: {d.get('madde_number')}"
        )
        if d.get("fasl_number") is not None:
            header += f" | فصل: {d.get('fasl_number')}"
        if d.get("page_numbers"):
            header += f" | صفحات: {d.get('page_numbers')}"
        blocks.append(header + "\n" + d["text"])
    return "\n\n---\n\n".join(blocks)


@timed_node("generate_answer")
def generate_answer_node(state: AgentState) -> AgentState:
    debug_logs = state.get("debug_logs", [])
    
    query = state.get("rewritten_query", "").strip()
    docs = state.get("reranked_docs", [])

    if not docs:
        debug_logs.append("generate_answer: no reranked docs")
        return {
            **state,
            "final_answer": "اطلاعات مرتبطی یافت نشدد.",
            "debug_logs": debug_logs
        }

    context = build_legal_context(docs)

    system_prompt = (
        "You are a legal assistant.\n\n"
        "You must answer the question using ONLY the provided legal contexts.\n"
        "Do NOT use any outside knowledge.\n\n"
        "CRITICAL RULE (VERY IMPORTANT):\n"
        "You MUST choose EXACTLY ONE of the following behaviors:\n\n"
        "A) If the provided contexts contain enough information to answer the question:\n"
        "- Provide the answer.\n"
        "- Do NOT include the sentence \"اطلاعات مرتبطی یافت نشد\" anywhere in your answer.\n\n"
        "B) If the provided contexts do NOT contain enough information to answer the question:\n"
        "- Respond with EXACTLY this sentence and nothing else:\n"
        "اطلاعات مرتبطی یافت نشد.\n\n"
        "NEVER mix A and B.\n"
        "If you choose A, follow these rules:\n"
        "- Answer the question DIRECTLY and CONCISELY and do not add any nonrelevant information.\n"
        "- Structure the answer explicitly as a response to the question.\n"
        "- Do NOT restate the legal text verbatim.\n"
        "- Do NOT include meta sentences such as references to articles unless strictly necessary.\n"
        "- Prefer short bullet points when listing items.\n"
    )

    answer = call_llm(
        system_prompt,
        f"Question:\n{query}\n\nContexts:\n{context}"
    ).strip()

    return {
        **state,
        "final_answer": answer,
        "debug_logs": debug_logs
    }

# =====================================================
# Graph
# =====================================================
graph = StateGraph(AgentState)

graph.add_node("classify_intent", classify_intent_node)
graph.add_node("greeting", greeting_node)
graph.add_node("abusive", abusive_node)
graph.add_node("rewrite_query", rewrite_query_node)
graph.add_node("extract_metadata", extract_metadata_node)
graph.add_node("context_retrieve", context_retrieve_node)
graph.add_node("rerank", rerank_node)
graph.add_node("generate_answer", generate_answer_node)

graph.set_entry_point("classify_intent")

def route_intent(state: AgentState):
    if state["intent"] == "Greeting":
        return "greeting"
    if state["intent"] == "Abusive":
        return "abusive"
    return "rewrite_query"   # LawQuestion

graph.add_conditional_edges(
    "classify_intent",
    route_intent,
    {
        "greeting": "greeting",
        "abusive": "abusive",
        "rewrite_query": "rewrite_query"
    }
)

graph.add_edge("rewrite_query", "extract_metadata")
graph.add_edge("extract_metadata", "context_retrieve")
graph.add_edge("context_retrieve", "rerank")

def route_after_rerank(state: AgentState) -> str:
    if state.get("should_retry"):
        return "context_retrieve"
    return "generate_answer"


graph.add_conditional_edges(
    "rerank",
    route_after_rerank,
    {
        "context_retrieve": "context_retrieve",
        "generate_answer": "generate_answer"
    }
)

graph.add_edge("generate_answer", END)
graph.add_edge("greeting", END)
graph.add_edge("abusive", END)

agent = graph.compile()

# =====================================================
# Public API
# =====================================================
def run_agent(query: str):
    state: AgentState = {
        "query": query,
        "retry_count": 0,
        "timings": {}
    }

    final_state = agent.invoke(state)

    # debug logs
    for log in final_state.get("debug_logs", []):
        print(log)

    #choose contexts
    docs = (
        final_state.get("reranked_docs")
        #or final_state.get("retrieved_docs")
        or []
    )

    raw_contexts = []
    contexts_meta = []

    for i, d in enumerate(docs, start=1):
        text = d.get("text")
        if not text:
            continue

        raw_contexts.append(text)
        contexts_meta.append({
            "text": text,
            "document_name": d.get("document_name", "نامشخص"),
            "page_numbers": d.get("page_numbers", []),
            "madde_number": d.get("madde_number"),
            "fasl_number": d.get("fasl_number"),
        })

    return {
        "question": query,
        "answer": final_state.get("final_answer", ""),
        "intent": final_state.get("intent", ""),

        # contexts
        "raw_contexts": raw_contexts,                 # for RAGAS
        "contexts_meta": contexts_meta,               # for display

        "retry_count": final_state.get("retry_count", 0),
        "timings": final_state.get("timings", {}),
    }
