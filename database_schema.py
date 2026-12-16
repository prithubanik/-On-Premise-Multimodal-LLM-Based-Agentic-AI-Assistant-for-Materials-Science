import os
import hashlib
import uuid
import logging
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==========================================
# 1. PYDANTIC MODELS (The IMFAA Schema)
# ==========================================

class ContentBlock(BaseModel):
    """Represents a single sequential element on a page."""
    block_type: str = Field(..., description="Must be 'text', 'table', or 'figure'.")
    content: str = Field(..., description="The raw text, markdown table, or detailed figure analysis.")
    image_path: Optional[str] = Field(default=None, description="Absolute path to the image if block_type is 'figure'.")

class TemporalLinks(BaseModel):
    """Stores the doubly-linked list references for continuous narrative flow."""
    previous_node_id: Optional[str] = Field(default=None, description="UUID of the previous page. Null if Page 1.")
    next_node_id: Optional[str] = Field(default=None, description="UUID of the next page. Null if last page.")

class IMFAAPayload(BaseModel):
    """The massive-context Multi-Modal structure stored in Qdrant."""
    page_id: str = Field(..., description="The unique UUID of this specific page node.")
    document_id: str = Field(..., description="Unique identifier for the entire PDF document.")
    doc_name: str = Field(..., description="Human-readable name of the document.")
    page_number: int = Field(..., description="The sequential page number.")
    
    # The Sequential Flow
    content_sequence: List[ContentBlock] = Field(..., description="Ordered list of text, tables, and figures on this page.")
    
    # The 40k Context Payload
    full_context: str = Field(..., description="The massive concatenated text of the entire page for the embedding model.")
    
    # IMFAA Specific Metadata Tracking
    metadata: Dict[str, Any] = Field(default_factory=dict, description="JSON dict storing materials, equipment, or experimental tags.")
    
    temporal_links: TemporalLinks


# ==========================================
# 2. DETERMINISTIC UUID GENERATOR
# ==========================================

def generate_page_uuid(document_id: str, page_number: int) -> str:
    """
    Generates a mathematically predictable UUID based on document ID and page number.
    Ensures we can forward-link nodes before they are even created.
    """
    unique_string = f"{document_id}_page_{page_number}"
    hash_object = hashlib.md5(unique_string.encode('utf-8'))
    return str(uuid.UUID(hash_object.hexdigest()))


# ==========================================
# 3. QDRANT DATABASE CONNECTION
# ==========================================

class QdrantManager:
    def __init__(self, collection_name: str = "imfaa_research_vault"):
        self.collection_name = collection_name
        self.qdrant_host = os.environ.get("QDRANT_HOST", "localhost")
        self.qdrant_port = int(os.environ.get("QDRANT_PORT", 6333))
        
        logger.info(f"Connecting to IMFAA Qdrant Vault at {self.qdrant_host}:{self.qdrant_port}...")
        self.client = QdrantClient(host=self.qdrant_host, port=self.qdrant_port)
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Creates the collection if it doesn't exist. Tuned for high-capacity embeddings."""
        try:
            collections_response = self.client.get_collections()
            collection_names = [collection.name for collection in collections_response.collections]

            if self.collection_name not in collection_names:
                logger.info(f"Collection '{self.collection_name}' not found. Initializing new IMFAA Vault...")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=4096, # Adjust if your new 40k model outputs a different dimension (e.g., 3584, 8192)
                        distance=Distance.COSINE 
                    )
                )
                logger.info(f"Collection '{self.collection_name}' created successfully.")
            else:
                logger.info(f"Collection '{self.collection_name}' is active and ready.")
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant collection: {e}")
            raise

# --- TEST THE SCHEMA (Optional run) ---
if __name__ == "__main__":
    doc_id = "alloy_stress_test_01"
    page_1_id = generate_page_uuid(doc_id, 1)
    page_2_id = generate_page_uuid(doc_id, 2)
    
    # Example of how the new sequential layout looks in code
    test_payload = IMFAAPayload(
        page_id=page_1_id,
        document_id=doc_id,
        doc_name="Titanium Alloy Stress Analysis",
        page_number=1,
        content_sequence=[
            ContentBlock(block_type="text", content="The objective of this experiment is to test the tensile strength..."),
            ContentBlock(block_type="table", content="| Material | Temp | \n|---|---| \n| Ti-6Al-4V | 20C |"),
            ContentBlock(block_type="figure", content="Graph showing the stress-strain curve.", image_path="/images/fig1.png")
        ],
        full_context="The objective of this experiment is to test the tensile strength... [TABLE] Material: Ti-6Al-4V at 20C... [FIGURE] Graph showing the stress-strain curve.",
        metadata={"materials": ["Ti-6Al-4V"], "test_type": "Tensile Strength"},
        temporal_links=TemporalLinks(previous_node_id=None, next_node_id=page_2_id)
    )
    
    print("\nIMFAA Schema Validation Passed. Payload Structure:")
    print(test_payload.model_dump_json(indent=2))