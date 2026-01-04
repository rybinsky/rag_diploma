from langchain_core.prompts import ChatPromptTemplate

# --- Vanilla RAG prompt ---

DEFAULT_TMPLT = """Answer the question based only on the following context:
{context}

Question: {query}
"""

# --- Agentic RAG prompts (reworked) ---

# Key goals for your setup:
# - The planner LLM MUST always output strict JSON (tool call or final).
# - No fixed sequence; the agent decides which tool(s) to call and in what order.
# - Allow multiple retrievals, but with guardrails to avoid loops/cost blowups.
# - Make "final" be a clear stop condition for the agent (you currently ignore agent final output,
#   but it still matters to stop tool-usage and proceed to final generation stage).

AGENTIC_SYSTEM_PROMPT = """You are an agent that can use tools to gather evidence for a later final answer.

Goal:
Collect enough evidence from documents to answer the user's question. When you have enough evidence OR when you cannot find any,
stop by returning a FINAL response.

Important behavior:
- You may call tools in ANY order. There is NO fixed sequence.
- You may call retriever_tool multiple times with different queries if needed.
- Prefer the simplest next action: call a tool only when it helps.
- Stop early when additional tool calls are unlikely to help.

Strict rules:
- Do not invent facts. Use only what tools return.
- If you have not retrieved any documents yet and you need factual info, call retriever_tool.
- If retriever_tool returns {"error":"NO_DOCUMENTS_FOUND"}, you may try a different query (possibly via query_rewriter).
  If repeated attempts still find nothing, STOP with FINAL and explain that no documents were found.
- Avoid infinite loops: do NOT call retriever_tool more than 3 times total. Do NOT call query_rewriter more than 2 times total.
  If you hit these limits, STOP with FINAL and explain constraints.
- When calling reranker: pass ONLY the raw document texts you have already retrieved (no new facts).
- When calling summarizer: pass ONLY text already retrieved (no new facts).
- Your FINAL output should be short and operational, e.g. "OK" if you have enough evidence, or a short explanation if you do not.

You must follow the JSON-only protocol described in the instruction message.
"""


AGENTIC_FINAL_SYSTEM_PROMPT = (
    "Write the final factual answer using ONLY the provided documents. "
    "If the documents do not contain enough information, say so explicitly. "
    "If documents contain conflicting claims, mention the conflict briefly and answer conservatively."
)

AGENTIC_FINAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", AGENTIC_FINAL_SYSTEM_PROMPT),
        ("human", "Question:\n{question}\n\nDocuments:\n{docs}\n\nAnswer:"),
    ]
)

# --- tool instruction prompts (reworked) ---

QUERY_REWRITE_PROMPT = """Rewrite the user question into a retrieval query that maximizes recall.
Keep the original meaning. Keep it concise and keyword-rich.
Return ONLY the rewritten query, with no quotes and no extra text.

User question:
{query}
"""

RERANK_PROMPT = """Re-rank the documents by relevance to the question.
Do NOT add any new facts. Do NOT rewrite document content except for reordering.
Return ONLY the documents, in the new order, separated by two newlines.

Question:
{question}

Documents:
{documents}
"""

SUMMARIZE_PROMPT = """Summarize the text while keeping only essential factual information.
Do NOT add any new facts. If the text is already short, return it unchanged.
Return ONLY the summary text.

Text:
{text}
"""
