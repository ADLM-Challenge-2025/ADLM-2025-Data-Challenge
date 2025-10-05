# --- Filename: src/utils/ui_helpers.py ---

import streamlit as st
import os
from langchain_core.documents import Document
from typing import List, Dict

def display_sources_in_expander(sources: List[Document]):
    """
    Formats and displays source documents inside a Streamlit expander.
    This is designed to be called directly within a chat message.

    Args:
        sources (List[Document]): A list of source document objects.
    """
    if not sources:
        return

    with st.expander("📚 View Sources"):
        for doc in sorted(sources, key=lambda x: x.metadata.get("source", "")):
            source_name = os.path.basename(doc.metadata.get("source", "Unknown"))
            page_number = doc.metadata.get("page", -1)
            display_page = f" (Page: {page_number + 1})" if page_number >= 0 else ""
            
            # Create a clean, one-line snippet
            content_snippet = ' '.join(doc.page_content.strip().split())[:250]
            
            st.markdown(f"**{source_name}**{display_page}")
            st.info(f"*{content_snippet}...*")