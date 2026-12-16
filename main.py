import os
import sys
import re

# Forces Python to look for external files (like vision.py and academic_agent.py) in the current dir and /app
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
if "/app" not in sys.path:
    sys.path.append("/app")

import tempfile
import cv2
import json
import base64
import streamlit as st
import logging
from qdrant_client.http import models

from summarizer import rebuild_and_summarize_document, generate_dense_rag_summary

# ==========================================
# 0. PAGE CONFIG (MUST BE FIRST)
# ==========================================
st.set_page_config(page_title="IMFAA Research Assistant", layout="wide", page_icon="🔬")

# ==========================================
# 1. AUTHENTICATION & FILE HELPERS
# ==========================================
USERS_FILE = os.environ.get("USERS_FILE", "/app/users.json")

def load_users():
    """Loads users. Safely handles empty or corrupted JSON files."""
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {} # Return empty dict if file is blank or corrupted
    return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)

def get_base64_image(image_path_no_ext):
    """Tries multiple extensions (case-insensitive) and returns base64 string + correct MIME type."""
    extensions = ['.png', '.jpg', '.jpeg', '.svg', '.PNG', '.JPG', '.JPEG', '.SVG']
    for ext in extensions:
        path = f"{image_path_no_ext}{ext}"
        if os.path.exists(path):
            with open(path, "rb") as f:
                b64_str = base64.b64encode(f.read()).decode()
                if ext.lower() == '.svg':
                    mime_type = "image/svg+xml"
                elif ext.lower() in ['.jpg', '.jpeg']:
                    mime_type = "image/jpeg"
                else:
                    mime_type = "image/png"
                return b64_str, mime_type
    return "", "image/png"

# Initialize Auth State
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

# ==========================================
# 2. TOP-NOTCH 3D CSS & UI THEMING
# ==========================================
LOGIN_BG_B64, LOGIN_MIME = get_base64_image("/app/Logo/studium-mit-zukunft,46943_proportional_9")
AALEN_LOGO_B64, AALEN_MIME = get_base64_image("/app/Logo/hs aalen logo")

if not st.session_state.logged_in:
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:{LOGIN_MIME};base64,{LOGIN_BG_B64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        .login-box {{
            background: rgba(0, 0, 0, 0.65);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5), inset 0 2px 4px 0 rgba(255, 255, 255, 0.1);
            padding: 40px;
            max-width: 450px;
            margin: 100px auto;
            color: #FFFFFF;
            text-align: center;
            position: relative;
            z-index: 10;
        }}
        .login-box h1 {{
            color: #FFFFFF !important;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.8);
            font-weight: 800;
            margin-top: 10px;
        }}
        .stTextInput label, .stMarkdown p {{
            color: #FFFFFF !important;
            font-weight: 600;
        }}
        .stTextInput input {{
            background: rgba(0, 0, 0, 0.5) !important;
            color: white !important;
            border: 1px solid rgba(255, 255, 255, 0.3) !important;
            border-radius: 10px !important;
            box-shadow: inset 2px 2px 5px rgba(0,0,0,0.6) !important;
        }}
        .stButton button {{
            background: linear-gradient(145deg, #1b5e20, #2e7d32) !important;
            color: white !important;
            border: none !important;
            border-radius: 12px !important;
            box-shadow: 4px 4px 10px rgba(0,0,0,0.5), inset 2px 2px 4px rgba(255,255,255,0.3) !important;
            font-weight: bold !important;
            width: 100%;
            transition: all 0.2s;
        }}
        .stButton button:active {{
            box-shadow: inset 4px 4px 10px rgba(0,0,0,0.6) !important;
            transform: translateY(2px);
        }}
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown(f'''
        <div class="login-box">
            <img src="data:{AALEN_MIME};base64,{AALEN_LOGO_B64}" style="max-width: 180px; margin-bottom: 10px;">
            <h1>🔬 IMFAA Portal</h1>
    ''', unsafe_allow_html=True)
    
    tabs = st.tabs(["Login", "Register"])
    
    with tabs[0]:
        log_user = st.text_input("Username", key="log_user")
        log_pass = st.text_input("Password", type="password", key="log_pass")
        if st.button("Access Vault"):
            users = load_users()
            if log_user in users and users[log_user] == log_pass:
                st.session_state.logged_in = True
                st.session_state.username = log_user
                st.rerun()
            else:
                st.error("Invalid credentials. Did you register first?")
                
    with tabs[1]:
        reg_user = st.text_input("New Username", key="reg_user")
        reg_pass = st.text_input("New Password", type="password", key="reg_pass")
        if st.button("Create Clearance"):
            users = load_users()
            if reg_user in users:
                st.error("Username already exists.")
            elif reg_user and reg_pass:
                users[reg_user] = reg_pass
                save_users(users)
                st.success("Registration successful! Please click the Login tab to access the vault.")
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop() 

# ==========================================
# 3. MAIN APP CSS & BACKEND IMPORTS
# ==========================================
st.markdown(f"""
    <style>
    .stApp {{ 
        background-color: #FFFFFF; color: #000000;
    }}
    [data-testid="stSidebar"] {{
        background-color: rgba(232, 245, 233, 0.95) !important;
        backdrop-filter: blur(10px);
        border-right: 1px solid #C8E6C9;
    }}
    .stMarkdown, p, h1, h2, h3, label {{ color: #1A1A1A !important; }}
    .stChatMessage {{
        background-color: rgba(248, 249, 250, 0.9) !important;
        backdrop-filter: blur(5px);
        border: 1px solid #E9ECEF;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        color: #000000 !important;
        padding: 1.5rem;
    }}
    .source-tag {{
        font-size: 0.75rem; color: #1B5E20; background-color: #C8E6C9;
        padding: 4px 10px; border-radius: 10px; font-weight: bold;
        display: inline-block; margin-top: 10px;
    }}
    .stButton button {{
        border-radius: 20px; border: 1px solid #1B5E20; color: #1B5E20;
        background-color: transparent; font-weight: 600; transition: all 0.2s ease-in-out;
    }}
    .stButton button:hover {{ background-color: #1B5E20; color: white; }}
    </style>
""", unsafe_allow_html=True)

from retrieval_engine import TemporalRetriever
from database_schema import QdrantManager

if "VISION_QDRANT_HOST" not in os.environ:
    os.environ["VISION_QDRANT_HOST"] = "qdrant_vision"

try:
    import vision
except Exception as e:
    st.sidebar.error(f"⚠️ Vision DB Offline: {e}")
    vision = None

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("IMFAA_UI")

PROF_DOCS_DIR = os.environ.get("PROF_DOCS_PATH", "/app/documents/professor_docs")
SHARED_DOCS_DIR = os.environ.get("SHARED_DOCS_PATH", "/app/documents/shared_docs")
SAFE_VISION_PATH = os.environ.get("VISION_DATA_PATH", "/app/data/vision_images")

os.makedirs(PROF_DOCS_DIR, exist_ok=True)
os.makedirs(SHARED_DOCS_DIR, exist_ok=True)
os.makedirs(SAFE_VISION_PATH, exist_ok=True)

def draw_bounding_boxes(image_path, detections):
    img = cv2.imread(image_path)
    if img is None: return image_path
    for det in detections:
        x, y, w, h = det["box"]
        label = det["label"][:15]
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x, y - 20), (x + text_w, y), (0, 0, 0), -1)
        cv2.putText(img, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    out_path = image_path.replace(".png", "_annotated.png")
    cv2.imwrite(out_path, img)
    return out_path

@st.cache_resource
def load_engines():
    return TemporalRetriever(), QdrantManager()

retriever, qdrant_manager = load_engines()

# --- INITIALIZE SESSION STATE VARIABLES ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_doc_id" not in st.session_state:
    st.session_state.current_doc_id = "Not Selected"
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# ==========================================
# 4. SIDEBAR (MANAGEMENT & CONTROLS)
# ==========================================
with st.sidebar:
    st.markdown(f"**Operator:** {st.session_state.username}")
    if st.button("🚪 Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()
    st.divider()

    st.title("🔬 IMFAA")
    st.caption("Materials Research Intelligence")
    st.divider()
    
    st.subheader("📁 Vault Management")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded_file:
        doc_id = uploaded_file.name.replace(".pdf", "")
        save_path = os.path.join(SHARED_DOCS_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ '{uploaded_file.name}' uploaded!")
        st.session_state.current_doc_id = doc_id

    if st.button("🔄 Check Sync Status"):
        pending = len([f for f in os.listdir(PROF_DOCS_DIR) if f.endswith(".pdf")]) + \
                  len([f for f in os.listdir(SHARED_DOCS_DIR) if f.endswith(".pdf")])
        st.info(f"Syncing: {pending} docs" if pending > 0 else "All synced!")

    if st.button("🔄 Sync Vision Pipeline"):
        if not vision:
            st.error("⚠️ Vision Backend is Offline.")
        elif not os.path.exists(SAFE_VISION_PATH):
            st.error(f"⚠️ Vision data folder not found at: {SAFE_VISION_PATH}")
        else:
            with st.spinner("Scanning and Vectorizing Images..."):
                existing_records = vision.q_client.scroll(
                    collection_name=vision.VISION_COLLECTION_NAME, limit=1000, with_payload=True
                )[0]
                indexed_files = {p.payload.get("original_filename") for p in existing_records if p.payload}
                
                all_images = [f for f in os.listdir(SAFE_VISION_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.czi'))]
                new_images = [img for img in all_images if img not in indexed_files]
                
                if not new_images:
                    st.info("Vision Database is up to date!")
                else:
                    for img in new_images:
                        img_path = os.path.join(SAFE_VISION_PATH, img)
                        st.write(f"Indexing: {img}...")
                        vision.ingest_to_vault(img_path)
                    st.success(f"✅ Successfully ingested {len(new_images)} new images!")

    st.divider()

    st.subheader("📊 Database Statistics")
    try:
        doc_count = qdrant_manager.client.count(collection_name=qdrant_manager.collection_name).count
    except Exception:
        doc_count = 0
        
    try:
        vision_count = vision.q_client.count(collection_name=vision.VISION_COLLECTION_NAME).count if vision else 0
    except Exception:
        vision_count = 0
        
    pipeline_count = len([f for f in os.listdir(PROF_DOCS_DIR) if f.endswith(".pdf")]) + \
                     len([f for f in os.listdir(SHARED_DOCS_DIR) if f.endswith(".pdf")])
                     
    if vision and os.path.exists(SAFE_VISION_PATH):
        img_pipeline_count = len([f for f in os.listdir(SAFE_VISION_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.czi'))])
    else:
        img_pipeline_count = 0

    col_stat1, col_stat2 = st.columns(2)
    col_stat1.metric("📄 Doc Vectors", doc_count)
    col_stat2.metric("🖼️ Vision DB", vision_count)
    st.metric("⏳ Pipeline Queue", f"{pipeline_count} PDFs | {img_pipeline_count} Images")

    st.divider()
    
    st.subheader("🧠 Intelligence Settings")
    reasoning_mode = st.radio("Search Depth:", ["Fast Insight", "Auto-Route", "Deep Research"], index=1)
    global_search = st.checkbox("🌍 Global Search (All Docs)", value=True)
    if not global_search:
        st.session_state.current_doc_id = st.text_input("Active Doc ID:", value=st.session_state.current_doc_id)

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    with st.expander("⚙️ Advanced Tools"):
        delete_id = st.text_input("Doc ID to Delete:")
        if st.button("Confirm Deletion"):
            if delete_id:
                qdrant_manager.client.delete(
                    collection_name=qdrant_manager.collection_name,
                    points_selector=models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=delete_id))])
                )
                st.warning(f"Deleted {delete_id}")

# ==========================================
# 5. MAIN CHAT INTERFACE
# ==========================================
imfaa_logo_path = None
for ext in ['.png', '.jpg', '.jpeg', '.svg', '.PNG', '.JPG', '.JPEG', '.SVG']:
    if os.path.exists(f"/app/Logo/logo_imfaa{ext}"):
        imfaa_logo_path = f"/app/Logo/logo_imfaa{ext}"
        break

col_logo_left, col_logo_right = st.columns([3, 1])

with col_logo_left:
    if imfaa_logo_path:
        st.image(imfaa_logo_path, width=300)
    else:
        st.title("IMFAA Research Assistant")

with col_logo_right:
    if AALEN_LOGO_B64:
        st.markdown(f'<div style="text-align: right;"><img src="data:{AALEN_MIME};base64,{AALEN_LOGO_B64}" width="200"></div>', unsafe_allow_html=True)


if not st.session_state.messages:
    st.markdown("### 🔍 Vault Ready.")
    st.info("I am ready to analyze alloys, magnetic properties, and experimental setups from your database.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        if "vision_hits" in msg and msg["vision_hits"]:
            cols = st.columns(min(len(msg["vision_hits"]), 5))
            for idx, hit in enumerate(msg["vision_hits"]):
                with cols[idx]:
                    st.image(hit["img_path"], use_container_width=True)
                    st.markdown(f"**Match: {hit['score'] * 100:.1f}%**")
                    with st.expander("AI Description"):
                        st.write(hit["desc"])
                        
        elif msg.get("images"):
            cols = st.columns(min(len(msg["images"]), 3))
            for idx, img in enumerate(msg["images"]):
                if os.path.exists(img):
                    caption_text = f"Source: {msg.get('doc_id')}" if msg.get("doc_id") else "Visual Result"
                    cols[idx % 3].image(img, width=400, caption=caption_text)

st.markdown("---")

# --- CHAT WINDOW IN-LINE IMAGE UPLOADER ---
chat_image_upload = st.file_uploader(
    "📎 Attach Micrograph or Spectral Visual Element for In-Context Search:", 
    type=["png", "jpg", "jpeg", "tif", "tiff"],
    key=f"vision_upload_{st.session_state.uploader_key}"
)

if prompt := st.chat_input("Ask a research question..."):
    
    # Store the reference handle for execution processing before we cycle the widget identification state key
    active_upload = chat_image_upload

    # IMMEDIATELY increment tracking reference index flag to clear widget element completely out of visual viewport memory
    if active_upload:
        st.session_state.uploader_key += 1

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                # 1. Initialize variables so they exist for history tracking
                vision_hits_payload = []
                images_to_show = []
                doc_ref = "?"
                page_ref = "?"
                prompt_lower = prompt.lower()
                
                vision_text_triggers = ["show me images of", "find images of", "picture of", "pictures of", "image of", "images of"]
                is_text_to_vision = any(kw in prompt_lower for kw in vision_text_triggers)
                
                # ==========================================
                # ROUTE 1: MULTIMODAL VISION QUERY
                # ==========================================
                if active_upload:
                    if not vision:
                        st.error("⚠️ Vision Backend is currently offline.")
                        answer = "Vision database connection failed during startup."
                        doc_ref, page_ref = "Error", "?"
                    else:
                        # 1. Save the uploaded image securely
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                            tmp.write(active_upload.getbuffer())
                            temp_img_path = tmp.name
                        
                        safe_temp_path = vision.process_and_save_image(temp_img_path) or temp_img_path
                        
                        # --- THE ROUTING LOGIC ---
                        is_similarity = any(kw in prompt_lower for kw in ["similar", "like this", "match", "compare"])
                        is_detection = any(kw in prompt_lower for kw in ["detect", "find defects", "locate"])
                        
                        # ⚡ FAST LANE 1: Instant Similarity Search (Takes ~10 seconds)
                        if is_similarity:
                            st.info("🧠 Running Semantic Vision Matching...")
                            metadata = vision.extract_image_metadata(safe_temp_path)
                            search_query = f"{metadata.get('modality', '')} {metadata.get('material', '')}. {metadata.get('description', '')}"
                            hits = vision.search_vault(search_query, limit=5)
                            
                            answer = (f"**Vision Analysis:** I identified your uploaded image as **{metadata.get('material', 'Unknown')}** "
                                      f"via **{metadata.get('modality', 'Unknown')}**.\n\n"
                                      f"Here are the top {len(hits)} most structurally similar images from the Vault:")
                            st.markdown(answer)
                            
                            if hits:
                                cols = st.columns(len(hits))
                                for idx, hit in enumerate(hits):
                                    payload = hit["payload"]
                                    score = hit["score"]
                                    img_path = payload.get("display_path")
                                    if img_path and os.path.exists(img_path):
                                        with cols[idx]:
                                            st.image(img_path, use_container_width=True)
                                            st.markdown(f"**Match: {score * 100:.1f}%**")
                                            desc = payload.get("description", "No description available.")
                                            with st.expander("AI Description"): st.write(desc)
                                        vision_hits_payload.append({"img_path": img_path, "score": score, "desc": desc})
                            doc_ref, page_ref = "Vision Vault", "?"

                        # ⚡ FAST LANE 2: Instant Object Detection (Takes ~5 seconds)
                        elif is_detection:
                            st.info("🤖 Running Autonomous Object Detection...")
                            det_results = vision.extract_defect_coordinates(safe_temp_path, target_classes=prompt, sensitivity="NORMAL")
                            if det_results.get("count", 0) > 0:
                                annotated_img = draw_bounding_boxes(safe_temp_path, det_results["detections"])
                                images_to_show = [annotated_img]
                                answer = f"✅ **Detection Complete.** I found **{det_results['count']}** matches for '{prompt}'."
                            else:
                                images_to_show = [safe_temp_path]
                                answer = f"⚠️ **No objects found.** I could not detect any '{prompt}'."
                            st.markdown(answer)
                            for img_path in images_to_show: st.image(img_path, width=400)
                            doc_ref, page_ref = "Local Upload", "?"

                        # 🐢 HEAVY LANE 3: Autonomous Multimodal Agent (Cross-Domain Vault Search)
                        else:
                            from multimodal_agent import run_multimodal_agent
                            
                            st.info("🧠 Initializing Cross-Domain Research Agent (Checking Text, Vision & APIs)...")
                            answer = run_multimodal_agent(user_prompt=prompt, image_path=safe_temp_path)
                            
                            # --- FIXED: Render the markdown answer immediately to the UI ---
                            st.markdown("### 🧠 Autonomous Cross-Analysis")
                            st.markdown(answer)
                            
                            images_to_show = [safe_temp_path]
                            doc_ref = "Multimodal Agent"
                            page_ref = "Cross-Vault Synthesis"

                # ==========================================
                # ROUTE 2: TEXT-TO-IMAGE SEARCH
                # ==========================================
                elif is_text_to_vision and vision:
                    st.info(f"🖼️ Searching Vision Vault for: '{prompt}'...")
                    hits = vision.search_vision_by_text(prompt, limit=5)
                    
                    answer = f"Here are the top images matching your description from the Vision Vault:"
                    st.markdown(answer)
                    
                    if hits:
                        cols = st.columns(min(len(hits), 5))
                        for idx, hit in enumerate(hits):
                            payload = hit["payload"]
                            score = hit["score"]
                            img_path = payload.get("display_path")
                            if img_path and os.path.exists(img_path):
                                with cols[idx]:
                                    st.image(img_path, use_container_width=True)
                                    st.markdown(f"**Relevance: {score * 100:.1f}%**")
                                    desc = payload.get("description", "No description available.")
                                    with st.expander("AI Description"): st.write(desc)
                                vision_hits_payload.append({"img_path": img_path, "score": score, "desc": desc})
                    else:
                        st.warning("No matching images found in the Vision Vault.")
                        
                    doc_ref, page_ref = "Text-to-Vision", "?"

                # ==========================================
                # NEW ROUTE - FAST LANE 4: DENSE SIMILARITY RAG SUMMARIZER
                # ==========================================
                elif any(keyword in prompt_lower for keyword in ["summary of", "summarize", "complete summary"]):
                    st.info("⚡ Fast Lane 4 Activated: Running Dense Semantic Vector RAG Assembly...")
                    
                    with st.spinner("Retrieving target matrix coordinates and walking linked chunks..."):
                        # Execute the dense RAG summary by passing the natural language string directly
                        answer = generate_dense_rag_summary(prompt, qdrant_manager.client)
                        
                        st.markdown("---")
                        st.markdown(answer)
                        
                    doc_ref = "Dense Vector Search Matrix"
                    page_ref = "Reconstructed Chunk Context Space"

                # ==========================================
                # NEW ROUTE - FAST LANE 4: DOCUMENT SUMMARIZER
                # ==========================================
                elif any(keyword in prompt_lower for keyword in ["summary of", "summarize", "complete summary"]):
                    st.info("⚡ Fast Lane 4 Activated: Rebuilding JSON Linked Chunks & Extracting Technical Summary...")
                    
                    # Pulls out title wrapped inside single or double quotes
                    title_match = re.search(r'["\'“‘](.*?)["\'”’]', prompt)

                    if title_match:
                        # .strip() cleanly removes any accidental leading/trailing spaces the user typed
                        extracted_title = title_match.group(1).strip() 
                        with st.spinner(f"Walking database linked-list for document: '{extracted_title}'..."):
                            answer = rebuild_and_summarize_document(extracted_title, qdrant_manager.client)
                            st.markdown("---")
                            st.markdown(answer)
                            
                        doc_ref = f"Summary: {extracted_title}"
                        page_ref = "Complete Document Assembly"
                    else:
                        answer = "⚠️ Formatting Error: Please wrap the document title in quotation marks. Example: write a summary of 'Inconel 718 Laser Melting'"
                        st.error(answer)
                        doc_ref, page_ref = "Formatting Error", "?"

                # ==========================================
                # ROUTE 3: TEXT QUERY (Fast Insight vs Heavy Agent)
                # ==========================================
                else:
                    if reasoning_mode == "Fast Insight":
                        st.info("⚡ Executing Fast Local Retrieval (Bypassing External APIs)...")
                        import ollama
                        
                        main_model = os.environ.get("MODEL", "gemma4:31b")
                        response = ollama.chat(
                            model=main_model, 
                            messages=[{'role': 'user', 'content': prompt}]
                        )
                        answer = response['message']['content']
                        doc_ref = "Fast Query"
                        page_ref = "Local Model"
                        
                        st.markdown("### ⚡ Fast Insight")
                        st.markdown(answer)
                        
                    else:
                        from academic_agent import run_academic_agent
                        
                        st.info("🧠 Orchestrating Local & Academic Search Engines...")
                        
                        agent_result = run_academic_agent(prompt)
                        answer = agent_result.get("final_answer", "No response found.")
                        
                        images_to_show = agent_result.get("images", [])
                        doc_ref = "Academic Agent"
                        page_ref = "Multiple Sources"

                        st.markdown("### 🧠 Agent Synthesis")
                        st.markdown(answer)

                        if images_to_show:
                            st.markdown("**Visual Output:**")
                            cols = st.columns(min(len(images_to_show), 3))
                            for idx, img_path in enumerate(images_to_show):
                                if os.path.exists(img_path):
                                    cols[idx % 3].image(img_path, width=400)

                # ==========================================
                # SAVE TO HISTORY
                # ==========================================
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "images": images_to_show,
                    "vision_hits": vision_hits_payload,
                    "doc_id": doc_ref,
                    "page": page_ref
                })

                # Force UI rerun to update state immediately and visually drop the image from the input box area
                st.rerun()

            except Exception as e:
                st.error(f"System Error: {e}")
                logger.error(f"Fail: {e}", exc_info=True)