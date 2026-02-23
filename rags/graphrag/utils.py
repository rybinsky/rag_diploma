from typing import Any, List, Optional

import pandas as pd


def _df_in_context(df: pd.DataFrame) -> pd.DataFrame:
    if "in_context" in df.columns:
        return df.loc[df["in_context"] == True]
    return df


def extract_retrieved_contexts(context_text: str, context_records: Optional[Any]) -> List[str]:
    """
    Возвращает реальные текстовые фрагменты, которые GraphRAG положил в контекст.
    Приоритет:
      1) context_records["sources"].text
      2) context_records["text_units"].text / content
      3) context_records["reports"].summary / content
      4) fallback: [context_text]
    """
    if context_records is None:
        return [context_text]

    try:
        if not isinstance(context_records, dict):
            return [context_text]

        out: List[str] = []

        # 1) ✅ Sources: это обычно самый “реальный” retrieved контент
        src = context_records.get("sources") or context_records.get("source")
        if isinstance(src, pd.DataFrame) and len(src) > 0:
            src2 = _df_in_context(src)
            text_col = "text" if "text" in src2.columns else ("content" if "content" in src2.columns else None)
            if text_col:
                out.extend(src2[text_col].astype(str).tolist())

        # 2) Text units (если GraphRAG их возвращает)
        if not out:
            tu = context_records.get("text_units") or context_records.get("text_unit") or context_records.get("texts")
            if isinstance(tu, pd.DataFrame) and len(tu) > 0:
                tu2 = _df_in_context(tu)
                text_col = "text" if "text" in tu2.columns else ("content" if "content" in tu2.columns else None)
                if text_col:
                    out.extend(tu2[text_col].astype(str).tolist())

        # 3) Reports (summary / content)
        if not out:
            rep = context_records.get("community_reports") or context_records.get("reports")
            if isinstance(rep, pd.DataFrame) and len(rep) > 0:
                rep2 = _df_in_context(rep)
                rep_col = (
                    "summary"
                    if "summary" in rep2.columns
                    else ("content" if "content" in rep2.columns else ("report" if "report" in rep2.columns else None))
                )
                if rep_col:
                    out.extend(rep2[rep_col].astype(str).tolist())

        return out if out else [context_text]

    except Exception:
        return [context_text]
