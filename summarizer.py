# summarizer.py
from qdrant_client import QdrantClient
from qdrant_client.http import models
import ollama
import streamlit as st
import logging

# --- NEW IMPORT ---
from rag_logger import log_ragas_interaction

logger = logging.getLogger(__name__)

def generate_dense_rag_summary(user_query: str, client: QdrantClient, collection_name: str = "imfaa_research_vault") -> str:
    """
    Performs a dense semantic similarity lookup across the vector space, fetches 
    ALL chunks matching the document_id, reconstructs the text via IMFAA's 
    temporal_links (with page_number fallback), and generates a structured report.
    """
    
    # STEP 1: Generate embeddings for the user's natural language request
    try:
        embedding_response = ollama.embeddings(
            model="qwen3-embedding:8b",
            prompt=user_query
        )
        query_vector = embedding_response["embedding"]
    except Exception as e:
        return f"❌ Error generating query embedding vector: {str(e)}"

    # STEP 2: Execute a dense semantic search to locate the target document anchor
    try:
        search_response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=5,
            with_payload=True
        )
        search_hits = search_response.points
    except Exception as e:
        return f"❌ Error querying vector space from Qdrant: {str(e)}"
    
    if not search_hits:
        return "❌ Error: Dense RAG retrieval found zero semantically similar segments matching your prompt."

    # STEP 3: Identify the true document tracking identifier value (IMFAA Schema: 'document_id')
    target_doc_id = None
    for hit in search_hits:
        payload = hit.payload
        if payload and payload.get("document_id"):
            target_doc_id = payload.get("document_id")
            break

    if not target_doc_id:
        return "❌ Error: Found matching text segments, but payload lacks the 'document_id' field."

    # STEP 4: Secondary Filter Scroll - Pull ALL chunks belonging to this document_id
    try:
        results, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=target_doc_id))
                ]
            ),
            limit=1000,  # High limit to fully pull larger scientific papers
            with_payload=True
        )
    except Exception as e:
        return f"❌ Error retrieving document structure from Qdrant: {str(e)}"

    if not results:
        return f"❌ Error: Could not locate database chunks for document_id: '{target_doc_id}'"

    # Map all pulled entries by their point ID
    all_chunks_map = {str(point.id): point.payload for point in results if point.payload}

    # STEP 5: IMFAA Schema Context Reconstruction Engine
    full_text_segments = []
    visited_ids = set()
    
    # Locate the absolute beginning chunk of the chain (Page 1)
    start_chunk = None
    start_node_key = None
    
    for node_id, payload in all_chunks_map.items():
        temporal_links = payload.get("temporal_links", {})
        prev_id = temporal_links.get("previous_node_id")
        
        # If previous_node_id is explicitly None or missing, we found the start!
        if prev_id in [None, "", "None", "null", "NULL"] or str(prev_id) not in all_chunks_map:
            start_chunk = payload
            start_node_key = node_id
            break

    # Absolute fallback: Sort by IMFAA 'page_number' if the temporal links are completely broken
    if not start_chunk:
        sorted_nodes = sorted(all_chunks_map.items(), key=lambda item: item[1].get("page_number", 9999))
        start_node_key, start_chunk = sorted_nodes[0]

    # Walk the IMFAA temporal_links graph
    current_chunk = start_chunk
    current_node_id = start_node_key
    
    while current_chunk:
        # Extract from IMFAA's specific 'full_context' field
        chunk_text = current_chunk.get("full_context", "")
        if chunk_text:
            full_text_segments.append(chunk_text)
        
        if current_node_id:
            visited_ids.add(str(current_node_id))

        # Check the nested next_node_id
        temporal_links = current_chunk.get("temporal_links", {})
        next_id = temporal_links.get("next_node_id")
        next_id_str = str(next_id) if next_id else None
        
        if next_id_str and next_id_str not in visited_ids and next_id_str in all_chunks_map:
            current_chunk = all_chunks_map[next_id_str]
            current_node_id = next_id_str
        else:
            # Emergency Bridge: Find remaining pages sorted by 'page_number'
            remaining = [(k, v) for k, v in all_chunks_map.items() if k not in visited_ids]
            if remaining:
                remaining_sorted = sorted(remaining, key=lambda item: item[1].get("page_number", 9999))
                current_node_id, current_chunk = remaining_sorted[0]
            else:
                current_chunk = None

    complete_document_text = "\n\n".join(full_text_segments)

    if not complete_document_text.strip():
        return f"⚠️ Warning: Assembled document context for '{target_doc_id}' is empty."

    # STEP 6: Dense Material Science Technical Extraction Prompt
    system_instruction = """You are a Senior Material Scientist and Metadata Auditor at IMFAA. 
    Your task is to write an exhaustive, deeply technical, and structured summary based on the provided document text. 
    You must maintain extreme factual rigidity. Retain all precise numerical values, alloy designations, microstructural phases, and processing metrics. 
    
    Strictly format your response using the following Markdown template:
    
    ## 📑 TECHNICAL SUMMARY REPORT
    
    ### 1. PRESENT EXPERIMENTATION & METHODOLOGY
    * **Objective:** [What specific material problem, phase transformation, or property optimization is being investigated?]
    * **Material/Alloy System:** [State exact compositions, designations, or purity levels mentioned.]
    * **Experimental Setup & Equipment:** [Detail specific equipment like SEM, EBSD, XRD, or testing links, including parameters like voltage, etching agents, etc.]
    * **Process Parameters:** [List precise temperatures, times, strain rates, cooling vectors, or pressures.]
    
    ### 2. KEY TECHNICAL FINDINGS & OBSERVATIONS
    * [Provide highly detailed points capturing structural features, grain size variations, boundary characteristics, or microstructural attributes.]
    * [Include exact phase identifications (e.g., martensite volume fraction, beta-transus temperatures) with specific values.]
    
    ### 3. QUANTITATIVE RESULTS & METRICS
    * [List mechanical property values: Tensile strength (MPa), hardness (HV), elongation (%), yield points, or error tolerances.]
    * [List any specific spectral peak values, intensity ratios, or orientation textures discovered.]
    
    ### 4. PROPONENT FUTURE WORK & RECOMMENDATIONS
    * [What are the explicitly stated or logical next steps for this project?]
    * [Detail any missing variables, suggested parameter expansions, or proposed upcoming characterization techniques.]
    
    CRITICAL RULE: Do not use conversational filler (e.g., "This document discusses...", "Based on the text..."). Jump straight into the technical breakdown. If a section has no data in the text, write "Not specified in document context".
    """

    user_payload = f"SOURCE FILE ID: {target_doc_id}\n\nDOCUMENT CONTENT:\n{complete_document_text}"
    
    try:
        response = ollama.generate(
            model="gemma4:31b", 
            system=system_instruction,
            prompt=user_payload,
            options={"temperature": 0.1}  # Pinning temperature low prevents data hallucinations
        )
        
        final_answer = response['response']

        # ==========================================
        # --- NEW RAGAS EVALUATION LOGGING STEP ---
        # ==========================================
        try:
            log_ragas_interaction(
                query=user_query, 
                contexts=full_text_segments, 
                generated_answer=final_answer, 
                source_engine="Dense_Summarizer"
            )
        except Exception as log_error:
            logger.error(f"Failed to log RAGAS payload: {log_error}")

        return final_answer
    except Exception as e:
        return f"❌ Error executing local LLM summarization engine block: {str(e)}"


def rebuild_and_summarize_document(doc_title: str, client: QdrantClient, collection_name: str = "imfaa_research_vault") -> str:
    """
    Ensures structural backward compatibility for internal imports.
    """
    synthetic_query = f"Provide a complete technical summary of the document: {doc_title}"
    return generate_dense_rag_summary(synthetic_query, client, collection_name)