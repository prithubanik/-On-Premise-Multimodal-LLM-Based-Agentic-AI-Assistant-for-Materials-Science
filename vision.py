import os
import uuid
import json
import re
import cv2
import numpy as np
from PIL import Image
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue

# --- MICROSCOPY IMPORTS ---
try:
    import tifffile
    from aicspylibczi import CziFile
except ImportError:
    print("CRITICAL: Libraries missing. Run: pip install aicspylibczi tifffile numpy imagecodecs opencv-python qdrant-client")

# =========================================================================
# CONFIGURATION & INITIALIZATION (ISOLATED VISION ENVIRONMENT)
# =========================================================================

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
VLM_MODEL = os.getenv("VLM_MODEL", "gemma4:31b")
EMBED_MODEL = os.getenv("TEXT_EMBEDDING_MODEL", "qwen3-embedding:8b") 

VISION_DATA_PATH = os.getenv("VISION_DATA_PATH", r"E:\Prithu\new_vision_images") 
VISION_DISPLAY_DIR = os.path.join(os.getcwd(), "vision_display_cache")

VISION_QDRANT_HOST = os.getenv("VISION_QDRANT_HOST", "localhost")
VISION_QDRANT_PORT = int(os.getenv("VISION_QDRANT_PORT", 6333)) 
VISION_COLLECTION_NAME = "imfaa_vision_vault"

ollama_client = ollama.Client(host=OLLAMA_HOST)

def init_vision_qdrant():
    """Initializes DB, dynamically matching vector size to avoid Dimension Errors."""
    client = QdrantClient(host=VISION_QDRANT_HOST, port=VISION_QDRANT_PORT)
    
    try:
        # Dynamically determine the vector output size of the chosen model (e.g. 4096 for qwen3)
        test_emb = ollama_client.embeddings(model=EMBED_MODEL, prompt="test")['embedding']
        actual_dim = len(test_emb)
    except Exception as e:
        print(f"Warning: Could not fetch test embedding. Defaulting to 4096. {e}")
        actual_dim = 4096

    collections = client.get_collections().collections
    collection_exists = any(c.name == VISION_COLLECTION_NAME for c in collections)
    
    if collection_exists:
        # Check if existing collection matches the model's dimension
        col_info = client.get_collection(VISION_COLLECTION_NAME)
        existing_dim = col_info.config.params.vectors.size
        if existing_dim != actual_dim:
            print(f"Dimension mismatch (Expected {actual_dim}, got {existing_dim}). Recreating vault...")
            client.delete_collection(VISION_COLLECTION_NAME)
            collection_exists = False
            
    if not collection_exists:
        client.create_collection(
            collection_name=VISION_COLLECTION_NAME,
            vectors_config=VectorParams(size=actual_dim, distance=Distance.COSINE),
        )
    return client

q_client = init_vision_qdrant()

# =========================================================================
# PART 1: IMAGE NORMALIZATION & CONVERSION
# =========================================================================

def normalize_scientific_image(img_array):
    if img_array is None: return None
    img_array = np.squeeze(img_array)
    if img_array.ndim == 3:
        if img_array.shape[2] == 4: img_array = img_array[:, :, :3]
        elif img_array.shape[0] == 4: img_array = np.transpose(img_array, (1, 2, 0))[:, :, :3]
        if img_array.shape[2] > 4: img_array = np.max(img_array, axis=0)

    img_float = img_array.astype(np.float32)
    p_min, p_max = np.percentile(img_float, (0.5, 99.5))
    img_float = np.clip(img_float, p_min, p_max)
    normalized = cv2.normalize(img_float, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)

def process_and_save_image(filepath):
    os.makedirs(VISION_DISPLAY_DIR, exist_ok=True)
    filename = os.path.basename(filepath)
    safe_name = f"{os.path.splitext(filename)[0]}_{uuid.uuid4().hex[:6]}.png"
    output_path = os.path.join(VISION_DISPLAY_DIR, safe_name)
    
    ext = os.path.splitext(filepath)[1].lower()
    img_array = None

    try:
        if ext == ".czi":
            with CziFile(filepath) as czi:
                img_data, _ = czi.read_image(C=0)
                img_array = np.squeeze(img_data)
        elif ext in [".tiff", ".tif"]:
            img_array = tifffile.imread(filepath)
        else:
            with Image.open(filepath) as img:
                img = img.convert("RGB")
                img_array = np.array(img)

        if img_array is not None:
            norm_img = normalize_scientific_image(img_array)
            Image.fromarray(norm_img).save(output_path)
            return output_path
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
    return None

# =========================================================================
# PART 2: STRUCTURED KNOWLEDGE EXTRACTION (LLM)
# =========================================================================

def extract_image_metadata(image_path):
    prompt = (
        "Analyze this scientific microscopy image. Return ONLY a valid JSON object with these exact keys:\n"
        "{\n"
        "  \"modality\": \"SEM, CT, XRM, Optical, or Unknown\",\n"
        "  \"material\": \"Identify material type if possible (e.g., Battery, Metal Alloy)\",\n"
        "  \"magnification\": \"Extract scale/mag if visible, else null\",\n"
        "  \"defects\": [\"list\", \"of\", \"visible\", \"defects\"],\n"
        "  \"metadata_embedded\": [\"any tech specs visible in the image boundaries\"],\n"
        "  \"description\": \"A professional 2-sentence summary of the microstructure\"\n"
        "}\n"
        "Return ONLY the JSON block."
    )
    
    try:
        response = ollama_client.chat(
            model=VLM_MODEL,
            messages=[{'role': 'user', 'content': prompt, 'images': [image_path]}]
        )
        raw_text = response['message']['content']
        json_str = re.search(r'\{.*\}', raw_text, re.DOTALL).group()
        return json.loads(json_str)
    except Exception as e:
        print(f"Metadata extraction failed: {e}")
        return {
            "modality": "Unknown", "material": "Unknown", "magnification": None,
            "defects": [], "metadata_embedded": [], "description": "Failed to analyze image."
        }

# =========================================================================
# PART 3: QDRANT INDEXING & RETRIEVAL
# =========================================================================

def ingest_to_vault(original_path):
    display_path = process_and_save_image(original_path)
    if not display_path: return None

    metadata = extract_image_metadata(display_path)
    
    search_string = f"{metadata['modality']} {metadata['material']}. {metadata['description']} Defects: {', '.join(metadata['defects'])}"
    embedding = ollama_client.embeddings(model=EMBED_MODEL, prompt=search_string)['embedding']
    
    payload = {
        "original_filename": os.path.basename(original_path),
        "display_path": display_path,
        **metadata
    }
    
    q_client.upsert(
        collection_name=VISION_COLLECTION_NAME,
        points=[PointStruct(id=str(uuid.uuid4()), vector=embedding, payload=payload)]
    )
    return payload

def search_vault(text_query, modality_filter=None, material_filter=None, limit=5):
    query_vector = ollama_client.embeddings(model=EMBED_MODEL, prompt=text_query)['embedding']
    
    must_conditions = []
    if modality_filter:
        must_conditions.append(FieldCondition(key="modality", match=MatchValue(value=modality_filter)))
    if material_filter:
        must_conditions.append(FieldCondition(key="material", match=MatchValue(value=material_filter)))
        
    query_filter = Filter(must=must_conditions) if must_conditions else None
        
    if hasattr(q_client, "search"):
        results = q_client.search(
            collection_name=VISION_COLLECTION_NAME,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=limit
        )
    else:
        response = q_client.query_points(
            collection_name=VISION_COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True
        )
        results = response.points
    
    # Return both the payload AND the similarity score
    return [{"payload": hit.payload, "score": hit.score} for hit in results]

# --- NEW: PURE TEXT-TO-IMAGE RETRIEVAL ---
def search_vision_by_text(prompt, limit=5):
    """
    Dedicated function for retrieving images using purely text prompts.
    Example Input: 'show some images of battery in xrm, or ct, maybe 1000x microscopy'
    """
    # 1. Convert the user's text description into a vector embedding
    query_vector = ollama_client.embeddings(model=EMBED_MODEL, prompt=prompt)['embedding']
    
    # 2. Perform a semantic similarity search across the Vision Database
    if hasattr(q_client, "search"):
        results = q_client.search(
            collection_name=VISION_COLLECTION_NAME,
            query_vector=query_vector,
            limit=limit
        )
    else:
        response = q_client.query_points(
            collection_name=VISION_COLLECTION_NAME,
            query=query_vector,
            limit=limit,
            with_payload=True
        )
        results = response.points
        
    # Return the payload (which contains the image path and description) and match score
    return [{"payload": hit.payload, "score": hit.score} for hit in results]

# =========================================================================
# PART 4: AUTONOMOUS OBJECT DETECTION
# =========================================================================

def get_detection_strategy(image_path, target_classes):
    prompt = (
        f"Microscopy CV Expert: User wants to detect '{target_classes}'.\n"
        "1. SHAPE: Return 'A' for ROUND (pores), 'B' for LINEAR (cracks), 'C' for IRREGULAR (rust/patches).\n"
        "2. CONTRAST: Is the defect usually DARKER or LIGHTER than background?\n"
        "Return EXACTLY in this format: 'Shape: A, Contrast: DARK'"
    )
    try:
        response = ollama_client.chat(
            model=VLM_MODEL, 
            messages=[{'role': 'user', 'content': prompt, 'images': [image_path]}],
            options={"temperature": 0.0}
        )
        resp_text = response['message']['content'].upper()
        
        mode = "ROUND"
        if "B" in resp_text or "LINEAR" in resp_text: mode = "LINEAR"
        elif "C" in resp_text or "IRREGULAR" in resp_text: mode = "IRREGULAR"
        
        contrast = "LIGHT" if "LIGHT" in resp_text else "DARK"
        return mode, contrast
    except:
        return "ROUND", "DARK"

def extract_defect_coordinates(image_path, target_classes, sensitivity="NORMAL"):
    img = cv2.imread(image_path)
    if img is None: return {"error": "Image not found"}
    
    mode, contrast = get_detection_strategy(image_path, target_classes)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    block_size = 21 if sensitivity == "NORMAL" else (11 if sensitivity == "HIGH" else 41)
    c_val = 5 if sensitivity == "NORMAL" else (2 if sensitivity == "HIGH" else 10)
    
    detections = []
    img_area = img.shape[0] * img.shape[1]

    if mode in ["ROUND", "IRREGULAR"]:
        type_flag = cv2.THRESH_BINARY_INV if contrast == "DARK" else cv2.THRESH_BINARY
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, type_flag, block_size, c_val)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE if mode == "ROUND" else cv2.MORPH_RECT, (3,3))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        if mode == "IRREGULAR": cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
            
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 30 < area < (img_area * 0.9):
                x, y, w, h = cv2.boundingRect(cnt)
                if mode == "ROUND":
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter > 0 and (4 * np.pi * (area / (perimeter * perimeter))) > 0.4:
                        detections.append({"label": target_classes, "box": [x, y, w, h]})
                else:
                    if max(w/h, h/w) < 5.0:
                        detections.append({"label": target_classes, "box": [x, y, w, h]})

    elif mode == "LINEAR":
        edges = cv2.Canny(blurred, 30 if sensitivity == "HIGH" else 50, 100 if sensitivity == "HIGH" else 150)
        dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            if cv2.arcLength(cnt, True) >= 40:
                x, y, w, h = cv2.boundingRect(cnt)
                if max(w/h, h/w) > 2.0:
                    detections.append({"label": target_classes, "box": [x, y, w, h]})

    detections = sorted(detections, key=lambda d: d["box"][2]*d["box"][3], reverse=True)
    
    return {
        "status": "success",
        "strategy": {"mode": mode, "contrast": contrast},
        "count": len(detections),
        "detections": detections 
    }