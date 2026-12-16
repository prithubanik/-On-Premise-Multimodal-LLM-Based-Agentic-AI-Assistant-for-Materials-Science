# evaluate_rag.py
import json
import pandas as pd
import os
import warnings
from datasets import Dataset
from ragas import evaluate

# 1. Suppress the Ragas DeprecationWarnings so your terminal stays clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

from ragas.run_config import RunConfig
from ragas.metrics import faithfulness, answer_relevancy
from langchain_ollama import ChatOllama, OllamaEmbeddings

# 2. Setup Local Ollama Models 
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MAIN_MODEL = os.environ.get("MODEL", "gemma4:31b")
EMBED_MODEL = os.environ.get("TEXT_EMBEDDING_MODEL", "qwen3-embedding:8b")

judge_llm = ChatOllama(model=MAIN_MODEL, base_url=OLLAMA_HOST)
judge_embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)

# 3. Load the logged data
data_list = []
try:
    with open("ragas_eval_log.json", "r", encoding="utf-8") as f:
        for line in f:
            data_list.append(json.loads(line))
except FileNotFoundError:
    print("❌ No log file found. Run some queries in the IMFAA UI first!")
    exit()

if not data_list:
    print("❌ Log file is empty. Run some queries in the IMFAA UI first!")
    exit()

# 4. Process Data & Protect the 'engine' column
df = pd.DataFrame(data_list)

# FIX 1: Safely handle old logs that don't have an engine label
if 'engine' not in df.columns:
    df['engine'] = 'Legacy_Log'
else:
    df['engine'] = df['engine'].fillna('Legacy_Log')

df = df.rename(columns={
    "question": "user_input",
    "contexts": "retrieved_contexts",
    "answer": "response"
})

dataset = Dataset.from_pandas(df)

# 5. Run the Evaluation
print(f"🔬 Starting RAGAS Evaluation on {len(data_list)} logged interactions...")
print("This may take a while as the local LLM judges each response.")

result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,         
        answer_relevancy      
    ],
    llm=judge_llm,
    embeddings=judge_embeddings,
    run_config=RunConfig(timeout=600, max_workers=1, max_retries=2)
)

# 6. Export and group by Engine
df_results = result.to_pandas()

# FIX 2: Forcefully glue the 'engine' column back into the final results table
df_results['engine'] = df['engine'].values

print("\n--- 📊 AVERAGE SCORES BY RAG ENGINE ---")
# Safely print the groupings
print(df_results.groupby('engine')[['faithfulness', 'answer_relevancy']].mean())

df_results.to_csv("imfaa_ragas_report.csv", index=False)
print("\n✅ Detailed report saved to imfaa_ragas_report.csv")