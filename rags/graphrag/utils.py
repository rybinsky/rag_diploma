from typing import Any, List, Optional

import pandas as pd


def extract_retrieved_contexts(context_text: str, context_records: Optional[Any]) -> List[str]:
    if context_records is None:
        return [context_text]

    out: List[str] = []
    try:
        if isinstance(context_records, dict):
            tu = context_records.get("text_units") or context_records.get("text_unit") or context_records.get("texts")
            if isinstance(tu, pd.DataFrame) and "in_context" in tu.columns:
                text_col = "text" if "text" in tu.columns else ("content" if "content" in tu.columns else None)
                if text_col:
                    out.extend(tu.loc[tu["in_context"] == True, text_col].astype(str).tolist())

            cr = context_records.get("community_reports") or context_records.get("reports")
            if isinstance(cr, pd.DataFrame) and "in_context" in cr.columns:
                rep_col = "report" if "report" in cr.columns else ("content" if "content" in cr.columns else None)
                if rep_col:
                    out.extend(cr.loc[cr["in_context"] == True, rep_col].astype(str).tolist())

        if not out:
            out = [context_text]
        return out
    except Exception:
        return [context_text]
