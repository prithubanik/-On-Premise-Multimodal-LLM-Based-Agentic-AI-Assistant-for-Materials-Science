import os
import json
import re
import base64
import logging
import time
from typing import Tuple, Optional, List, Dict, Any
from PIL import Image  
import ollama
from qdrant_client.http import models
from qdrant_client.models import PointStruct

from database_schema import QdrantManager, generate_page_uuid
from pdf_extractor import ExtractedPage

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TemporalProcessor:
    def __init__(self):
        self.ollama_host = os.environ.get("OLLAMA_HOST", "http://ollama:11434")
        self.vision_model = os.environ.get("MODEL", "gemma4:31b")
        self.embedding_model = os.environ.get("TEXT_EMBEDDING_MODEL", "qwen3-embedding:8b")
        
        self.client = ollama.Client(host=self.ollama_host)
        self.qdrant_manager = QdrantManager()
        self.vision_loaded = False # Speed Fix: Track if vision model is in VRAM

        try:
            sample_emb = self.client.embeddings(model=self.embedding_model, prompt="test")['embedding']
            self.vector_dim = len(sample_emb)
            logger.info(f"Verified embedding dimension for {self.embedding_model}: {self.vector_dim}")
        except Exception as e:
            logger.warning(f"Could not verify embedding dimension. Defaulting to 4096. {e}")
            self.vector_dim = 4096

    def check_document_exists(self, doc_id: str) -> bool:
        try:
            existing = self.qdrant_manager.client.scroll(
                collection_name=self.qdrant_manager.collection_name,
                scroll_filter=models.Filter(
                    must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))]
                ),
                limit=1
            )
            return len(existing[0]) > 0
        except Exception:
            return False

    def _encode_image(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            return ""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def _unload_vision_model(self):
        """VRAM optimization: Only unload if the heavy vision model was used."""
        if not self.vision_loaded:
            return # Skip if already clear
            
        logger.info("🧹 Vision model detected in VRAM. Clearing for embedding task...")
        try:
            self.client.generate(model=self.vision_model, prompt="", keep_alive=0)
            self.vision_loaded = False
            time.sleep(1) 
        except:
            pass

    def _get_ironclad_embedding(self, text: str) -> List[float]:
        self._unload_vision_model()
        safe_text = text[:32000] if text else "Blank page content."

        try:
            res = self.client.embeddings(
                model=self.embedding_model, 
                prompt=safe_text,
                options={"num_ctx": 8192} 
            )
            emb = res.get('embedding', [])
            if not emb:
                raise ValueError("Ollama returned an empty embedding list.")
            return emb
        except Exception as e:
            logger.error(f"Embedding backend crashed: {e}. Using safe Zero-Vector ({self.vector_dim} dims).")
            return [0.0] * self.vector_dim

    def _parse_llm_json(self, raw_text: str) -> dict:
        """Safely parses JSON to prevent formatting crashes."""
        try:
            clean_text = raw_text.strip()
            match = re.search(r"```(?:json)?\s*(.*?)\s*```", clean_text, re.DOTALL | re.IGNORECASE)
            if match:
                return json.loads(match.group(1))
            return json.loads(clean_text)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON from LLM: {e}")
            return {
                "metadata": {"materials_mentioned": [], "experimental_setup": "Unknown"},
                "content_sequence": [{"block_type": "text", "content": raw_text[:2000]}]
            }

    def _perform_agentic_crop(self, page_image_path: str, box_2d: List[float], output_path: str) -> str:
        """Crops images from scans if PyMuPDF missed them."""
        try:
            with Image.open(page_image_path) as img:
                width, height = img.size
                ymin, xmin, ymax, xmax = box_2d
                left, top = (xmin / 1000) * width, (ymin / 1000) * height
                right, bottom = (xmax / 1000) * width, (ymax / 1000) * height
                crop = img.crop((left, top, right, bottom))
                crop.save(output_path)
                return output_path
        except Exception as e:
            logger.error(f"Agentic crop failed: {e}")
            return page_image_path

    def _describe_figure_and_translate(self, image_path: str, context_text: str) -> str:
        """
        The Language Bridge: Look at image (with German context) 
        but explain it in English.
        """
        self.vision_loaded = True
        encoded = self._encode_image(image_path)
        if not encoded:
            return "Technical figure (Unreadable)."

        prompt = f"""
        Analyze this scientific figure. The surrounding document language is German.
        Provide a detailed technical description IN ENGLISH. 
        Context: {context_text[:1000]}
        RESPOND ONLY WITH THE ENGLISH DESCRIPTION.
        """
        
        logger.info(f"🔍 Generating fast English caption for extracted figure: {os.path.basename(image_path)}")
        try:
            res = self.client.generate(
                model=self.vision_model, 
                prompt=prompt, 
                images=[encoded],
                options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 300}
            )
            return res['response'].strip()
        except Exception as e:
            logger.error(f"Figure analysis failed: {e}")
            return "Technical figure description unavailable."

    def process_page_and_store(self, page_data: ExtractedPage, is_last_page: bool) -> None:
        logger.info(f"--- [PIPELINE] Analyzing Node: {page_data.document_id} | Page {page_data.page_number} ---")
        
        current_node_id = generate_page_uuid(page_data.document_id, page_data.page_number)
        previous_node_id = generate_page_uuid(page_data.document_id, page_data.page_number - 1) if page_data.page_number > 1 else None
        next_node_id = generate_page_uuid(page_data.document_id, page_data.page_number + 1) if not is_last_page else None

        word_count = len((page_data.raw_text or "").split())
        image_count = len(page_data.local_images)

        # ==========================================
        # ROUTER LOGIC
        # ==========================================
        
        if word_count > 50:
            # 🟢 THE HYBRID FAST LANE (Text is dominant)
            logger.info(f"⚡ Hybrid Lane: {word_count} words. Bridging German to English Search...")
            
            content_sequence = [{"block_type": "text", "content": page_data.raw_text}]
            full_context_builder = [page_data.raw_text]

            # 1. Generate English Keywords for the Native Text (Using your 31B model, but keeping it fast)
            self.vision_loaded = True 
            bridge_prompt = f"Extract exactly 5 English technical keywords that summarize this German text: {page_data.raw_text[:1500]}"
            try:
                english_keywords = self.client.generate(
                    model=self.vision_model, 
                    prompt=bridge_prompt,
                    options={"temperature": 0.0, "num_predict": 100} # Very short generation to keep it fast
                )['response'].strip()
                full_context_builder.append(f"\n[English Search Keywords]: {english_keywords}")
            except Exception as e:
                logger.error(f"Keyword generation failed: {e}")
                english_keywords = "Keywords unavailable."

            # 2. Process and translate Figure Captions
            for img_path in page_data.local_images:
                if os.path.exists(img_path):
                    figure_caption = self._describe_figure_and_translate(img_path, page_data.raw_text)
                    
                    content_sequence.append({
                        "block_type": "figure",
                        "image_path": img_path,
                        "caption": figure_caption
                    })
                    full_context_builder.append(f"\n[FIGURE DESCRIPTION (English)]: {figure_caption}")

            full_context_text = "\n".join(full_context_builder)
            metadata = {
                "materials_mentioned": "Refer to context", 
                "experimental_setup": "Refer to context",
                "language_bridge": english_keywords
            }

        else:
            # 🔴 THE VISION LANE (Scanned page or massive complex diagram)
            logger.info(f"👁️ Vision Lane: Page {page_data.page_number} lacks text ({word_count} words). Engaging full visual analysis.")
            self.vision_loaded = True
            
            all_images = []
            if page_data.page_image_path and os.path.exists(page_data.page_image_path):
                all_images.append(self._encode_image(page_data.page_image_path))
            for img_path in page_data.local_images:
                if os.path.exists(img_path):
                    all_images.append(self._encode_image(img_path))

            prompt = """
            ### ROLE: IMFAA Lead Data Architect. 
            This page appears to be a scanned document or complex diagram layout. 
            Extract all text accurately. Identify scientific figures, diagrams, and tables. 
            If the text is in German, provide brief English translations/summaries for the figure descriptions.
            If a figure is visible on the PRIMARY_IMAGE but was NOT provided as a SUB_IMAGE_CROP, provide its coordinates so I can crop it.
            RESPOND ONLY IN JSON.
            
            ### STRICT JSON SCHEMA
            {
                "metadata": {"materials_mentioned": [], "experimental_setup": ""},
                "content_sequence": [
                    {"block_type": "text | table | figure", "content": "description or OCR text (English preferred for figures)", "internal_id": int_or_null, "box_2d": [ymin, xmin, ymax, xmax]_or_null}
                ]
            }
            """

            try:
                response = self.client.generate(
                    model=self.vision_model,
                    prompt=prompt,
                    images=all_images,
                    format="json",
                    options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 1000} 
                )
                
                parsed_data = self._parse_llm_json(response['response'])
                content_sequence = parsed_data.get("content_sequence", [])
                full_context_builder = []
                
                # Execute Agentic Crops if PyMuPDF missed a figure!
                for i, block in enumerate(content_sequence):
                    b_type = str(block.get("block_type") or "text").lower()
                    if b_type == "figure":
                        idx, box = block.get("internal_id"), block.get("box_2d")
                        if idx is not None and isinstance(idx, int) and idx < len(page_data.local_images):
                            block["image_path"] = page_data.local_images[idx]
                        elif box and isinstance(box, list) and len(box) == 4:
                            crop_name = f"page_{page_data.page_number}_agent_crop_{i}.png"
                            crop_path = os.path.join(os.path.dirname(page_data.page_image_path), crop_name)
                            block["image_path"] = self._perform_agentic_crop(page_data.page_image_path, box, crop_path)
                            logger.info(f"📸 Agentic Crop Created: {crop_name}")
                        else:
                            block["image_path"] = page_data.page_image_path
                    
                    full_context_builder.append(f"[{b_type.upper()}]: {block.get('content', '')}")
                
                full_context_text = "\n\n".join(full_context_builder)
                metadata = parsed_data.get("metadata", {"materials_mentioned": [], "experimental_setup": "Unknown"})

            except Exception as e:
                logger.error(f"Vision analysis failed: {e}")
                return

        # ==========================================
        # 3. EMBEDDING & STORAGE (Shared by both lanes)
        # ==========================================
        vector = self._get_ironclad_embedding(full_context_text)

        payload = {
            "page_id": current_node_id,
            "document_id": page_data.document_id,
            "doc_name": page_data.document_id,
            "page_number": page_data.page_number,
            "content_sequence": content_sequence, 
            "full_context": full_context_text,      
            "metadata": metadata,
            "temporal_links": {"previous_node_id": previous_node_id, "next_node_id": next_node_id}
        }

        self.qdrant_manager.client.upsert(
            collection_name=self.qdrant_manager.collection_name,
            points=[PointStruct(id=current_node_id, vector=vector, payload=payload)]
        )
        
        logger.info(f"Page {page_data.page_number} securely stored in IMFAA Vault.")