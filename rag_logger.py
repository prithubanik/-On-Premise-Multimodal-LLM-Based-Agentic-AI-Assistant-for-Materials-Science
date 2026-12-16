# rag_logger.py
import json
import os
import logging

logger = logging.getLogger(__name__)

def log_ragas_interaction(query: str, contexts: list, generated_answer: str, source_engine: str, log_file="ragas_eval_log.json"):
    """
    Universally logs RAG interactions from any IMFAA engine for offline RAGAS evaluation.
    """
    # Ensure contexts are strictly a list of strings (RAGAS requirement)
    clean_contexts = [str(c) for c in contexts if c]
    
    # If the database failed to find anything, log it so RAGAS can penalize the retrieval score
    if not clean_contexts:
        clean_contexts = ["NO CONTEXT RETRIEVED"]

    log_entry = {
        "question": query,
        "contexts": clean_contexts, 
        "answer": generated_answer,
        "engine": source_engine # Tracks which agent handled the query (e.g., Dense_Summarizer, Heavy_Agent)
    }
    
    try:
        # Append to the log file without interrupting the active UI thread
        mode = 'a' if os.path.exists(log_file) else 'w'
        with open(log_file, mode, encoding='utf-8') as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        logger.error(f"Failed to write RAGAS log: {e}")