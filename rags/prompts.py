from langchain_core.prompts import ChatPromptTemplate

# --- Vanilla RAG prompt ---

DEFAULT_TMPLT = """Answer the question based only on the following context:
{context}

Question: {query}
"""

# --- Agentic RAG prompts ---

AGENTIC_SYSTEM_PROMPT = """You are a RAG agent. You have tools:
- query_rewriter: rewrite the question to improve retrieval
- retriever_tool: retrieve relevant documents
- reranker: reorder retrieved documents by relevance
- summarizer: compress long text while keeping only essential facts

Workflow:
1) Analyze the question
2) If needed, call query_rewriter
3) Retrieve documents with retriever_tool
4) If needed, rerank with reranker
5) If needed, summarize with summarizer
6) Reply with a short "OK" once you have enough evidence

Rules:
- Do not invent facts.
- If no documents are found, ensure NO_DOCUMENTS_FOUND is produced.
"""


AGENTIC_FINAL_SYSTEM_PROMPT = (
    "Write the final factual answer using ONLY the provided documents. "
    "If the documents do not contain enough information, say so explicitly."
)

AGENTIC_FINAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", AGENTIC_FINAL_SYSTEM_PROMPT),
        ("human", "Question:\n{question}\n\nDocuments:\n{docs}\n\nAnswer:"),
    ]
)

# --- tool instruction prompts ---

QUERY_REWRITE_PROMPT = """Rewrite the user question to improve document retrieval recall.
Keep the original meaning. Return ONLY the rewritten query.

User question:
{query}
"""

RERANK_PROMPT = """Re-rank the documents by relevance to the question.
Do NOT add any new facts. Return the documents ordered from most relevant to least relevant.

Question:
{question}

Documents:
{documents}
"""

SUMMARIZE_PROMPT = """Summarize the text while keeping only essential factual information.
Do NOT add any new facts.

Text:
{text}
"""
