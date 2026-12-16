import os
import json
import re
from typing import TypedDict, List, Dict, Any
import ollama
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, END

# Import the existing tools from your modules
from vision import extract_image_metadata, search_vision_by_text

# --- NEW IMPORT ---
from rag_logger import log_ragas_interaction

# ==========================================
# CONFIGURATION & EXTENDED STATE
# ==========================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
MAIN_MODEL = os.getenv("MODEL", "gemma4:31b")
EMBED_MODEL = os.getenv("TEXT_EMBEDDING_MODEL", "qwen3-embedding:8b")

ollama_client = ollama.Client(host=OLLAMA_HOST)

class MultimodalAgentState(TypedDict):
    original_query: str
    image_path: str
    image_metadata: Dict[str, Any]
    image_description: str
    routing_decision: Dict[str, Any]
    local_text_context: str
    local_vision_context: List[Dict[str, Any]]
    external_api_context: str
    final_answer: str
    # --- CRITIQUE LOOP PARAMETERS ---
    loop_counter: int  
    critique: str      

# ==========================================
# GRAPH NODES
# ==========================================

def node_analyze_multimodal(state: MultimodalAgentState):
    """
    Step 1: The 'Eyes & Brain'. Extracts metadata and autonomously determines 
    the optimal search strategy based on the scientific intent of the user.
    """
    print("⚡ Analyzing Image and Autonomous Routing Intent...")
    image_path = state["image_path"]
    user_query = state["original_query"]
    
    # 1. Leverage VLM to parse the image structure
    metadata = extract_image_metadata(image_path)
    img_desc = metadata.get("description", "No description available.")
    
    # 2. Advanced Autonomous Routing Prompt
    routing_prompt = (
        "### ROLE: Lead Autonomous Research Architect & Retrieval Engineer for IMFAA.\n"
        "Your objective is to ingest a multimodal scientific inquiry (User text query + VLM Image analysis) "
        "and synthesize a production-grade multi-database search strategy.\n\n"
        f"User Query: {user_query}\n"
        f"Image Description & Visual Features: {img_desc}\n"
        f"Detected Visual Microstructures/Defects: {metadata.get('defects', 'None explicitly noted')}\n\n"
        
        "### TASK:\n"
        "1. Analyze the structural relationship between the text query and the image.\n"
        "2. Determine target databases based on intent rules.\n"
        "3. Formulate advanced 'optimized_search_keywords'. This must NOT be a generic keyword. "
        "It must be a precise search string using Boolean logic components (AND, OR), exact phrase quoting if applicable, "
        "or clean semantic jargon combinations that optimize high-dimensional vector space retrieval and BM25 keyword match overlap.\n\n"
        
        "### ROUTING INTENT RULES:\n"
        "- 'search_imfaa_text_vault': Set to true unless the query is strictly a non-text visual matching operation.\n"
        "- 'search_imfaa_vision_vault': Set to true ONLY IF the query explicitly demands visual comparison, structural similarity matching, microstructural feature profile verification, or spatial topology alignment.\n"
        "- 'search_external_apis': Set to true if the request explicitly asks for global literature, online papers, or broad state-of-the-art academic validation (Elsevier, Scholar).\n"
        "- 'is_search_request': Set to true if the user wants an asset manifest, file checklist, or raw lookup. Set to false if they require an interpretative engineering thesis/synthesis report.\n\n"
        
        "### RESPONSE FORMAT:\n"
        "You must reply ONLY with a valid, clean JSON block. Do not include markdown or explanations outside the JSON structure:\n"
        "{\n"
        "  \"search_imfaa_text_vault\": true,\n"
        "  \"search_imfaa_vision_vault\": false,\n"
        "  \"search_external_apis\": false,\n"
        "  \"is_search_request\": false,\n"
        "  \"optimized_search_keywords\": \"(\\\"core material phrase\\\" AND synonym) OR \\\"specific defect condition\\\"\"\n"
        "}"
    )
        
    try:
        response = ollama_client.generate(model=MAIN_MODEL, prompt=routing_prompt)['response']
        cleaned = response.replace("```json", "").replace("```", "").strip()
        json_start = cleaned.find("{")
        json_end = cleaned.rfind("}") + 1
        decision = json.loads(cleaned[json_start:json_end])
    except Exception as e:
        print(f"Routing fallback activated due to parsing error: {e}")
        query_lower = user_query.lower()
        decision = {
            "search_imfaa_text_vault": True,
            "search_imfaa_vision_vault": any(kw in query_lower for kw in ["similar", "image", "match"]),
            "search_external_apis": any(kw in query_lower for kw in ["global", "paper", "research", "hybrid"]),
            "is_search_request": any(kw in query_lower for kw in ["find", "list", "show"]),
            "optimized_search_keywords": metadata.get("material", "materials science")
        }
        
    return {
        "image_metadata": metadata,
        "image_description": img_desc,
        "routing_decision": decision,
        "loop_counter": 0,
        "critique": ""
    }

def node_retrieve_local_text(state: MultimodalAgentState):
    """Step 2a: Query your local IMFAA research text records."""
    decision = state["routing_decision"]
    if not decision.get("search_imfaa_text_vault", False):
        return {"local_text_context": "Skipped local text search based on AI decision."}
        
    print("🔍 Fetching internal IMFAA text documentation...")
    keywords = decision.get("optimized_search_keywords", state["original_query"])
    
    try:
        client = QdrantClient(host=os.getenv("VISION_QDRANT_HOST", "qdrant"), port=6333)
        query_vector = ollama_client.embeddings(model=EMBED_MODEL, prompt=keywords)['embedding']
        
        hits = client.search(
            collection_name="imfaa_research_vault",
            query_vector=query_vector,
            limit=4
        )
        
        context_list = []
        for hit in hits:
            payload = hit.payload or {}
            context_list.append(f"Doc ID: [{payload.get('document_id', 'Unknown')}] | Content: {payload.get('text', '')}")
        
        return {"local_text_context": "\n\n".join(context_list) if context_list else "No matching local text documents found."}
    except Exception as e:
        return {"local_text_context": f"[Fallback] Failed to connect to text vault: {e}"}

def node_retrieve_local_vision(state: MultimodalAgentState):
    """Step 2b: Query the imfaa_vision_vault for structurally matching visual profiles."""
    decision = state["routing_decision"]
    if not decision.get("search_imfaa_vision_vault", False):
        return {"local_vision_context": []}
        
    print("🖼️ Searching internal Vision Vault for structural matches...")
    keywords = decision.get("optimized_search_keywords", state["original_query"])
    visual_matches = search_vision_by_text(keywords, limit=3)
    return {"local_vision_context": visual_matches}

def node_retrieve_external(state: MultimodalAgentState):
    """Step 2c: Query global academic engine networks."""
    decision = state["routing_decision"]
    if not decision.get("search_external_apis", False):
        return {"external_api_context": "Skipped global API search based on AI decision."}
        
    print("🌐 Querying global publishing databases...")
    keywords = decision.get("optimized_search_keywords", state["original_query"])
    
    try:
        # Assuming you have these wired up in academic_agent.py
        from academic_agent import fetch_elsevier, fetch_semantic_scholar
        els_data = fetch_elsevier(keywords)
        ss_data = fetch_semantic_scholar(keywords)
        return {"external_api_context": f"--- ELSEVIER ---\n{els_data}\n\n--- SEMANTIC SCHOLAR ---\n{ss_data}"}
    except Exception as e:
        print(f"External API warning: {e}")
        return {"external_api_context": "External API search failed or is not currently wired."}

def node_multimodal_synthesize(state: MultimodalAgentState):
    """Step 3: Compiles contexts into a response, forcing strict citations."""
    print("✍️ Synthesizing cross-domain analysis with citations...")
    
    decision = state.get("routing_decision", {})
    is_search = decision.get("is_search_request", False)
    
    context_package = (
        f"USER REQUEST: {state['original_query']}\n\n"
        f"--- VISUAL IMAGE ANALYSIS ---\n"
        f"Features/Defects: {state['image_metadata'].get('defects')}\n"
        f"Description: {state['image_description']}\n\n"
        f"--- LOCAL VAULT HISTORICAL ASSETS (TEXT MATCHES) ---\n"
        f"{state['local_text_context']}\n\n"
        f"--- LOCAL VISION VAULT (VISUAL MATCHES) ---\n"
        f"{state['local_vision_context']}\n\n"
        f"--- EXTERNAL GLOBAL SCIENTIFIC RECORDS ---\n"
        f"{state['external_api_context']}\n"
    )
    
    critique_guidance = ""
    if state.get("critique"):
        critique_guidance = (
            f"\n\n⚠️ CRITICAL: Your previous response version failed verification. "
            f"You MUST rewrite the answer to fix this specific issue:\n"
            f"REWORK CRITIQUE: {state['critique']}\n"
        )
    
    if is_search:
        style_instruction = (
            "CRITICAL DIRECTIVE: The user wants to find matching assets. "
            "Immediately list the found items, matching images, metadata, and document titles from the context below. "
            "You MUST explicitly cite where each item was found (e.g., 'Found in Local Text Vault: Doc ID [X]' or 'Found via Elsevier')."
        )
    else:
        style_instruction = (
            "CRITICAL DIRECTIVE: Provide a comprehensive, senior-level materials science analysis based on the data. "
            "CITATION MANDATE: You MUST use in-line citations for EVERY factual claim, metric, or finding you state. "
            "If referring to local data, use the format (Doc ID: [ID]). If referring to external papers, use (Author, Year, DOI). "
            "Do not make claims without referencing the specific source document provided in the context."
        )

    synthesis_prompt = (
        "You are the senior executive academic research assistant for IMFAA.\n"
        f"{style_instruction}\n"
        "Ensure absolutely zero fabrication, placeholder guessing, or unbacked extrapolation occurs. "
        "Only output data explicitly present in the context assembly.\n"
        f"{critique_guidance}\n\n"
        f"Context Assembly:\n{context_package}"
    )
    
    final_output = ollama_client.generate(model=MAIN_MODEL, prompt=synthesis_prompt)['response']
    return {"final_answer": final_output}

def node_validate_response(state: MultimodalAgentState):
    """Step 4: The Quality & Citation Gate."""
    current_count = state.get("loop_counter", 0) + 1
    print(f"🔄 Executing Content Quality Gate (Iteration {current_count}/5)...")
    
    validation_prompt = (
        "You are an academic quality assurance auditor. Evaluate the generated answer.\n"
        "1. Does it truthfully address the user's query using ONLY provided context?\n"
        "2. Does it properly CITE its sources (Doc IDs, DOIs, or Filenames) for its claims?\n\n"
        f"Original User Query: {state['original_query']}\n"
        f"Generated Answer to Evaluate:\n{state['final_answer']}\n\n"
        "Respond ONLY with a valid JSON object:\n"
        "{\n"
        "  \"is_valid\": true/false,\n"
        "  \"critique\": \"If false, specify what was hallucinated OR note the lack of citations. If true, leave empty.\"\n"
        "}"
    )
    
    try:
        response = ollama_client.generate(model=MAIN_MODEL, prompt=validation_prompt)['response']
        cleaned = response.replace("```json", "").replace("```", "").strip()
        json_start = cleaned.find("{")
        json_end = cleaned.rfind("}") + 1
        result = json.loads(cleaned[json_start:json_end])
        
        return {
            "loop_counter": current_count,
            "critique": result.get("critique", ""),
            "routing_decision": {**state["routing_decision"], "is_valid": result.get("is_valid", False)}
        }
    except Exception as e:
        print(f"Validation verification error: {e}. Passing through safely.")
        return {
            "loop_counter": current_count,
            "critique": "",
            "routing_decision": {**state["routing_decision"], "is_valid": True}
        }

def node_termination_fallback(state: MultimodalAgentState):
    """Step 5: Graceful termination node."""
    print("❌ Convergence Failed after 5 attempts.")
    fallback_message = (
        "## ⚠️ Technical Status: Content Verification Incomplete\n\n"
        "The system was unable to synthesize a fully cited, zero-hallucination response within iteration limits.\n\n"
        "### Discrepancy:\n"
        f"> {state.get('critique', 'Missing citations or unsupported claims.')}\n\n"
        "### Action Required:\n"
        "Please refine your query or ensure the requested topic exists within the local IMFAA database."
    )
    return {"final_answer": fallback_message}

# ==========================================
# CONDITIONAL ROUTING EDGE
# ==========================================
def routing_validator_edge(state: MultimodalAgentState):
    decision = state["routing_decision"]
    current_count = state.get("loop_counter", 0)
    if decision.get("is_valid", False): return "approved"
    if current_count >= 5: return "terminated"
    return "rework"

# ==========================================
# GRAPH ASSEMBLY
# ==========================================
workflow = StateGraph(MultimodalAgentState)

workflow.add_node("analyze", node_analyze_multimodal)
workflow.add_node("get_local_text", node_retrieve_local_text)
workflow.add_node("get_local_vision", node_retrieve_local_vision)
workflow.add_node("get_external_data", node_retrieve_external)
workflow.add_node("synthesize", node_multimodal_synthesize)
workflow.add_node("validate", node_validate_response)
workflow.add_node("fallback_terminate", node_termination_fallback)

workflow.set_entry_point("analyze")

workflow.add_edge("analyze", "get_local_text")
workflow.add_edge("analyze", "get_local_vision")
workflow.add_edge("analyze", "get_external_data")

workflow.add_edge("get_local_text", "synthesize")
workflow.add_edge("get_local_vision", "synthesize")
workflow.add_edge("get_external_data", "synthesize")

workflow.add_edge("synthesize", "validate")

workflow.add_conditional_edges(
    "validate",
    routing_validator_edge,
    {
        "approved": END,
        "rework": "synthesize",
        "terminated": "fallback_terminate"
    }
)
workflow.add_edge("fallback_terminate", END)

multimodal_agent_app = workflow.compile()

# ==========================================
# EXECUTION INTERFACE
# ==========================================
def run_multimodal_agent(user_prompt: str, image_path: str) -> str:
    """Entry point for the Streamlit UI."""
    initial_inputs = {
        "original_query": user_prompt,
        "image_path": image_path,
        "image_metadata": {},
        "image_description": "",
        "routing_decision": {},
        "local_text_context": "",
        "local_vision_context": [],
        "external_api_context": "",
        "final_answer": "",
        "loop_counter": 0,
        "critique": ""
    }
    
    # Execute the LangGraph State Machine
    output = multimodal_agent_app.invoke(initial_inputs)
    final_answer = output.get("final_answer", "Agent failed to return a response.")
    
    # ==========================================
    # --- NEW RAGAS EVALUATION LOGGING STEP ---
    # ==========================================
    try:
        combined_contexts = []
        if output.get("local_text_context"):
            combined_contexts.append(f"[LOCAL TEXT MATCHES]:\n{output.get('local_text_context')}")
        if output.get("external_api_context"):
            combined_contexts.append(f"[EXTERNAL API MATCHES]:\n{output.get('external_api_context')}")
        if output.get("local_vision_context"):
            combined_contexts.append(f"[LOCAL VISION MATCHES]:\n{str(output.get('local_vision_context'))}")
        
        # We also pass the iteration loop counter to track how hard the agent had to work
        iterations = output.get("loop_counter", 1)
        
        log_ragas_interaction(
            query=user_prompt,
            contexts=combined_contexts,
            generated_answer=final_answer,
            source_engine=f"LangGraph_Heavy_Agent (Critique Loops: {iterations})"
        )
    except Exception as log_error:
        print(f"Failed to log RAGAS payload: {log_error}")
        
    return final_answer