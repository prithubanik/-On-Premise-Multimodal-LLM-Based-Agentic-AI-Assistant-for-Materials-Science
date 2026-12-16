from langchain_ollama import OllamaLLM

import os
import json
import requests
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage

# ==========================================
# 1. API CONFIGURATION
# ==========================================
ELSEVIER_API_KEY = os.environ.get("ELSEVIER_API_KEY")
SS_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")

# ==========================================
# 2. MODEL INITIALIZATION
# ==========================================
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://ollama:11434")
MAIN_MODEL = os.environ.get("MODEL", "gemma4:31b")

# 3. Initialize with OllamaLLM. This is the magic bullet for the 404 error.
llm = OllamaLLM(base_url=OLLAMA_URL, model=MAIN_MODEL, temperature=0.1)

def fetch_semantic_scholar(query: str, limit: int = 3) -> str:
    """Fetches recent papers and DOIs from Semantic Scholar."""
    try:
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={query}&limit={limit}&fields=title,abstract,year,authors,externalIds,url"
        headers = {"x-api-key": SS_API_KEY} if SS_API_KEY else {}
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json().get("data", [])
            if not data: return ""
            
            results = ["### Semantic Scholar Results:"]
            for paper in data:
                authors = ", ".join([a.get("name", "") for a in paper.get("authors", [])][:3])
                doi = paper.get("externalIds", {}).get("DOI", "No DOI available")
                url = paper.get("url", "")
                results.append(
                    f"- **Title**: {paper.get('title')}\n"
                    f"  - **Year**: {paper.get('year')} | **Authors**: {authors}\n"
                    f"  - **DOI**: {doi} | **Link**: {url}\n"
                    f"  - **Abstract**: {paper.get('abstract', '')[:300]}...\n"
                )
            return "\n".join(results)
    except Exception as e:
        print(f"Semantic Scholar API Error: {e}")
    return ""

def fetch_elsevier(query: str, limit: int = 3) -> str:
    """Fetches peer-reviewed papers and DOIs from Elsevier/Scopus."""
    if ELSEVIER_API_KEY == "your_elsevier_key_here":
        return ""
        
    try:
        url = f"https://api.elsevier.com/content/search/scopus?query=all({query})&count={limit}"
        headers = {
            "Accept": "application/json",
            "X-ELS-APIKey": ELSEVIER_API_KEY
        }
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            entries = response.json().get("search-results", {}).get("entry", [])
            if not entries: return ""
                
            results = ["### Elsevier (Scopus) Results:"]
            for entry in entries:
                title = entry.get("dc:title", "Unknown Title")
                creator = entry.get("dc:creator", "Unknown Author")
                date = entry.get("prism:coverDate", "")[:4]
                doi = entry.get("prism:doi", "No DOI available")
                url = entry.get("prism:url", "")
                results.append(
                    f"- **Title**: {title}\n"
                    f"  - **Year**: {date} | **Author**: {creator}\n"
                    f"  - **DOI**: {doi} | **Link**: {url}\n"
                )
            return "\n".join(results)
    except Exception as e:
        print(f"Elsevier API Error: {e}")
    return ""

# ==========================================
# 2. STATE DEFINITION & LLM
# ==========================================
class AgentState(TypedDict):
    original_query: str
    is_research: bool
    optimized_search_terms: str
    thought_process: str
    local_context: str
    ss_results: str
    elsevier_results: str
    final_answer: str


# ==========================================
# 3. GRAPH NODES (CHAIN OF THOUGHT)
# ==========================================

def node_analyze_query(state: AgentState):
    """
    Step 1: Analyzes the query, decides if it needs external APIs, 
    and generates optimized search keywords.
    """
    prompt = (
        "You are an academic routing agent. Analyze the user query. "
        "1. Is this a scientific/academic research query? (true/false)\n"
        "2. What are the best 2-4 keywords to search academic databases for this?\n"
        "Respond strictly in valid JSON format: {'is_research': true, 'keywords': 'term1 term2'}"
        f"\n\nUser Query: {state['original_query']}"
    )
    
    try:
        response = llm.invoke(prompt)
        # Find JSON block in case the LLM wraps it in markdown
        json_str = response[response.find("{"):response.rfind("}")+1]
        decision = json.loads(json_str)
        
        return {
            "is_research": decision.get("is_research", False),
            "optimized_search_terms": decision.get("keywords", state["original_query"])
        }
    except Exception:
        # Fallback if parsing fails
        return {"is_research": True, "optimized_search_terms": state["original_query"]}

def node_local_search(state: AgentState):
    """Step 2: Always search the internal Qdrant Vault."""
    try:
        # Replace with your actual retriever import
        from retrieval_engine import TemporalRetriever
        retriever = TemporalRetriever()
        result = retriever.fetch_temporal_context(query=state["original_query"], reasoning_mode="Auto-Route")
        return {"local_context": result.get("answer", "No local data found.")}
    except Exception:
        return {"local_context": "No local data found."}

def node_external_apis(state: AgentState):
    """Step 3: If it's a research query, fetch from Elsevier and SS in parallel."""
    if not state["is_research"]:
        return {"ss_results": "", "elsevier_results": "", "thought_process": "Skipped external APIs (not classified as research)."}
        
    query = state["optimized_search_terms"]
    ss_data = fetch_semantic_scholar(query)
    els_data = fetch_elsevier(query)
    
    return {
        "ss_results": ss_data,
        "elsevier_results": els_data,
        "thought_process": f"Queried APIs for: '{query}'."
    }

def node_synthesize(state: AgentState):
    """
    Step 4: The Synthesizer. Uses Chain of Thought to merge Local and External data 
    into a beautifully structured Markdown response.
    """
    local = state.get("local_context", "").strip()
    ss = state.get("ss_results", "").strip()
    els = state.get("elsevier_results", "").strip()
    
    if not ss and not els and ("No local data found" in local or not local):
        return {"final_answer": "⚠️ **No Data Found.** Neither the internal vault nor the external academic APIs returned relevant information for this query."}

    prompt = (
        "You are an expert materials science research assistant. Follow a step-by-step Chain of Thought to answer the user's query.\n\n"
        "RULES:\n"
        "1. Synthesize the Local Vault data with the External API data into one cohesive answer.\n"
        "2. You MUST cite the source for every major claim using [Author, Year] or [Doc ID].\n"
        "3. At the end of your response, provide a 'References' section listing all cited papers with their exact Title and DOI.\n"
        "4. If information conflicts between the local vault and external APIs, explicitly note the discrepancy.\n"
        "5. Use clear Markdown headers (`##`, `###`) and bullet points.\n\n"
        f"USER QUERY: {state['original_query']}\n\n"
        f"--- LOCAL VAULT DATA ---\n{local}\n\n"
        f"--- SEMANTIC SCHOLAR DATA ---\n{ss}\n\n"
        f"--- ELSEVIER DATA ---\n{els}"
    )
    
    response = llm.invoke(prompt)
    return {"final_answer": response}

# ==========================================
# 4. BUILD THE STATE GRAPH
# ==========================================
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("Analyze", node_analyze_query)
workflow.add_node("LocalSearch", node_local_search)
workflow.add_node("APISearch", node_external_apis)
workflow.add_node("Synthesize", node_synthesize)

# Define Graph Flow
workflow.set_entry_point("Analyze")

# Fan out: Run local and external searches after analysis
workflow.add_edge("Analyze", "LocalSearch")
workflow.add_edge("Analyze", "APISearch")

# Fan in: Both searches converge to the Synthesizer
workflow.add_edge("LocalSearch", "Synthesize")
workflow.add_edge("APISearch", "Synthesize")

workflow.add_edge("Synthesize", END)

# Compile
academic_agent_app = workflow.compile()

def run_academic_agent(query: str) -> dict:
    """Entry point for the Streamlit UI."""
    inputs = {
        "original_query": query, 
        "is_research": False, 
        "optimized_search_terms": "",
        "thought_process": "",
        "local_context": "", 
        "ss_results": "", 
        "elsevier_results": "", 
        "final_answer": ""
    }
    return academic_agent_app.invoke(inputs)