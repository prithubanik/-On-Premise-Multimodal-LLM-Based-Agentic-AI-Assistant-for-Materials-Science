import os
import time
import base64
import logging
import re
import ollama
from typing import Optional
from qdrant_client.http import models
from database_schema import QdrantManager

# --- NEW IMPORT ---
from rag_logger import log_ragas_interaction 

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RetrievalEngine")

class TemporalRetriever:
    def __init__(self):
        self.ollama_host = os.environ.get("OLLAMA_HOST", "http://ollama:11434")
        self.vision_model = os.environ.get("MODEL", "gemma4:31b")
        self.embedding_model = os.environ.get("TEXT_EMBEDDING_MODEL", "qwen3-embedding:8b")
        self.client = ollama.Client(host=self.ollama_host)
        self.qdrant_manager = QdrantManager()

    def _encode_image(self, image_path: str) -> str:
        if not image_path or not os.path.exists(image_path):
            return None
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Encoding error: {e}")
            return None

    def _get_safe_embedding(self, text: str) -> list:
        try:
            self.client.generate(model=self.vision_model, prompt="", keep_alive=0)
        except:
            pass
        time.sleep(1.5)
        res = self.client.embeddings(model=self.embedding_model, prompt=text[:12000])
        return res['embedding']

    def fetch_temporal_context(self, query: str, document_id: Optional[str] = None, chat_history: str = "", reasoning_mode: str = "Auto-Route") -> dict:
        logger.info(f"🔬 IMFAA Query: '{query}'")

        # Page Detection Logic
        page_match = re.search(r"(?:page|p\.?|pg\.?)\s*(\d+)", query, re.IGNORECASE)
        target_page = int(page_match.group(1)) if page_match else None

        must_conditions = []
        if document_id and document_id != "Not Selected":
            must_conditions.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)))
        
        if target_page:
            must_conditions.append(models.FieldCondition(key="page_number", match=models.MatchValue(value=target_page)))
            logger.info(f"🎯 Precision Mode: Locking to Page {target_page}")

        active_filter = models.Filter(must=must_conditions) if must_conditions else None

        try:
            query_vector = self._get_safe_embedding(query)
            
            # Agentic Search Depth
            search_limit = 1 if target_page else (5 if reasoning_mode == "Deep Research" else (2 if reasoning_mode == "Fast Insight" else 4))
            
            response = self.qdrant_manager.client.query_points(
                collection_name=self.qdrant_manager.collection_name,
                query=query_vector,
                query_filter=active_filter,
                limit=search_limit,
                with_payload=True
            )
            
            if not response.points:
                return {"answer": "No information found in the vault matching these parameters.", "images": [], "anchor_page": target_page, "document_id": document_id}
            
            hits = [point.payload for point in response.points]
            primary_hit = hits[0]
            current_page = primary_hit.get('page_number')
            source_doc_id = primary_hit.get('document_id', document_id)
            
        except Exception as e:
            logger.error(f"Retrieval Failed: {e}")
            return {"answer": f"System Error: {e}", "images": [], "anchor_page": None, "document_id": None}

        # Context Assembly
        context_blocks = []
        
        # Preserve Temporal Flow for Primary Hit
        links = primary_hit.get("temporal_links", {})
        if not target_page: # Only expand context if not locked to a specific page
            for link_type in ["previous_node_id", "next_node_id"]:
                node_id = links.get(link_type)
                if node_id:
                    res = self.qdrant_manager.client.retrieve(
                        collection_name=self.qdrant_manager.collection_name, ids=[node_id], with_payload=True
                    )
                    if res:
                        p_num = res[0].payload.get('page_number')
                        context_blocks.append(f"[Adjacent Page {p_num}]: {res[0].payload.get('full_context')}")

        context_blocks.insert(1, f"-> [TARGET CONTENT - Doc: {source_doc_id} | Page {current_page}]: {primary_hit.get('full_context')}")

        # Preserve Cross-Reference Logic
        if len(hits) > 1:
            for i, hit in enumerate(hits[1:], start=2):
                context_blocks.append(f"\n--- [CROSS-REFERENCE #{i} - Doc: {hit.get('document_id')} | Page: {hit.get('page_number')}] ---\n{hit.get('full_context')}")

        temporal_flow = "\n\n".join(context_blocks)

        # Multimodal Harvesting
        ui_images = []
        llm_vision_input = []
        
        for hit in hits:
            hit_page = hit.get('page_number')
            for block in hit.get("content_sequence", []):
                if block.get("block_type") == "figure":
                    path = block.get("image_path")
                    if path and os.path.exists(path):
                        # Filter images: if target_page is set, strictly only take images from that page
                        if target_page and hit_page != target_page:
                            continue
                            
                        if path not in ui_images:
                            ui_images.append(path)
                            if len(llm_vision_input) < 3: 
                                encoded = self._encode_image(path)
                                if encoded: llm_vision_input.append(encoded)

        # Elite Researcher Prompt
        system_prompt = f"""
        ### ROLE
        You are the Lead IMFAA Research Architect. Analyze the technical vault data with absolute precision.

        ### OPERATING DIRECTIVES
        1. **Precision Retrieval**: {f"The user has specified PAGE {target_page}. Strictly analyze ONLY this page. Ignore all other adjacent context for facts." if target_page else "Synthesize findings across the primary hit and provided cross-references."}
        2. **Bibliography Filter**: Disregard any context segments that consist of Reference lists or Bibliographies.
        3. **Image Correlation**: Explicitly describe relevant figures using the format: "As seen in [Source, Page]..." 
        4. **Negative Constraint**: If hardware (e.g., batteries, magnets) is not explicitly mentioned in the provided text, state that the vault does not hold that specific data. Do not hallucinate.

        ### CONTEXT DATA
        {temporal_flow}

        ### CHAT HISTORY
        {chat_history if chat_history else "New Session"}

        ### USER QUERY
        {query}
        """

        try:
            response = self.client.generate(
                model=self.vision_model,
                prompt=system_prompt,
                images=llm_vision_input if llm_vision_input else None,
                options={"temperature": 0.1, "num_ctx": 8192}
            )
            
            answer_text = response['response'].strip()
            
            # Post-generation image filtering
            if "does not hold" in answer_text.lower() or "no information" in answer_text.lower():
                ui_images = [] 

            # ==========================================
            # --- NEW RAGAS EVALUATION LOGGING STEP ---
            # ==========================================
            try:
                log_ragas_interaction(
                    query=query, 
                    contexts=context_blocks, 
                    generated_answer=answer_text, 
                    source_engine=f"TemporalRetriever_{reasoning_mode.replace(' ', '_')}"
                )
            except Exception as log_error:
                logger.error(f"Failed to log RAGAS payload: {log_error}")

            return {
                "answer": answer_text,
                "images": ui_images,
                "anchor_page": current_page,
                "document_id": source_doc_id
            }
        except Exception as e:
            logger.error(f"Synthesis Failed: {e}")
            return {"answer": f"Error: {e}", "images": [], "anchor_page": current_page, "document_id": source_doc_id}