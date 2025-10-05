# --- Filename: src/utils/ui_helpers.py ---

import streamlit as st
import os
from langchain_core.documents import Document
from typing import List, Dict, Any

def display_sources(sources: List[Document]):
    """
    Displays the source documents in an interactive expander format in the Streamlit sidebar.

    Args:
        sources (List[Document]): A list of source document objects.
    """
    if not sources:
        return

    st.subheader("Source Documents")

    # Use a dictionary to group content by source file and page
    grouped_sources: Dict[str, Dict[int, List[str]]] = {}
    for doc in sources:
        source_name = os.path.basename(doc.metadata.get("source", "Unknown"))
        page_number = doc.metadata.get("page", -1)
        
        if source_name not in grouped_sources:
            grouped_sources[source_name] = {}
        if page_number not in grouped_sources[source_name]:
            grouped_sources[source_name][page_number] = []
        
        grouped_sources[source_name][page_number].append(doc.page_content)

    # Sort by filename for consistent display
    for source_name in sorted(grouped_sources.keys()):
        pages = grouped_sources[source_name]
        # Sort by page number
        for page_number in sorted(pages.keys()):
            # Add 1 for human-readable page numbers
            display_page = page_number + 1 if isinstance(page_number, int) and page_number >= 0 else "N/A"
            
            with st.expander(f"📄 {source_name}  (Page: {display_page})"):
                # Join all content snippets from the same page
                full_content = "\n\n---\n\n".join(pages[page_number])
                st.markdown(full_content)