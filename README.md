# Hybrid RAG Project: Space Missions
 
A **hybrid Retrieval-Augmented Generation (RAG)** system over a dataset of **10,500 space missions**. It combines **semantic vector search** (Sentence-Transformers + **FAISS**) with **structured SQL queries** (**DuckDB** / **SQLite**). A query router decides which retrieval path fits each question, and an **OpenAI** LLM turns the retrieved context into a natural-language answer. Experiments are tracked with **MLflow**, and the pipeline is exposed through a **FastAPI** endpoint.
 
---
 
## Why Hybrid?
 
Pure vector search is good for fuzzy, semantic questions (*"successful moon missions by NASA"*) but poor at exact aggregations and filters (*"how many missions are there?"*, *"show all failed missions"*). This project sends each query down the path that fits it:
 
| Question type | Example | Retrieval path |
|---|---|---|
| Aggregation | "How many missions are there in total?" | **SQL** → `COUNT(*)` |
| Exact filter | "Show me all failed missions" | **SQL** → `WHERE Status = 'Failed'` |
| Semantic / open-ended | "Successful moon missions by NASA" | **Vector search** (FAISS) → LLM |
 
---
 
## Architecture
 
```mermaid
flowchart LR
    subgraph Offline["Offline pipelines"]
        CSV[Space_Missions_Dataset.csv] --> ING[ingestion.py<br/>clean + build semantic_text]
        ING --> PROC[(processed CSV)]
        PROC --> EMB[embedding_pipeline.py<br/>all-MiniLM-L6-v2]
        EMB --> FAISS[(FAISS index)]
        EMB --> MLF[MLflow tracking]
        PROC --> SQLP[sql_pipeline<br/>SQLite table]
        PROC --> PDF[PDF pipeline<br/>one report per country]
    end
 
    subgraph Online["Query time"]
        Q[User query] --> R{Router}
        R -- count / aggregate --> DUCK[DuckDB SQL]
        R -- filter --> DUCK
        R -- semantic --> VS[FAISS top-k search]
        FAISS --> VS
        VS --> LLM[OpenAI gpt-4o-mini]
        LLM --> A[Answer]
        DUCK --> A
    end
 
    API[FastAPI /ask] --> Q
```
 
---
 
## Repository Structure
 
```
.
├── app/
│   ├── ingestion.py                  # load raw CSV, fill nulls, build semantic_text, save processed CSV
│   ├── embedding_pipeline.py         # embed semantic_text, build + save FAISS index, log to MLflow
│   ├── hybrid_rag_test.ipynb         # retrieval, LLM answer generation, DuckDB queries, hybrid router
│   ├── sql_pipeline.ipynb            # load processed data into SQLite (space_missions table)
│   ├── PDFgeneration_pipeline.ipynb  # generate one PDF mission report per country (ReportLab)
│   ├── rag_engine.ipynb              # engine setup for retrieval over PDFs + SQLite
│   └── api_test.ipynb                # FastAPI app: GET / and GET /ask?query=...
├── requirements.txt
└── .gitignore
```
 
---
 
## Pipeline Details
 
### 1. Ingestion (`ingestion.py`)
- Loads `data/Space_Missions_Dataset.csv` and fills missing values.
- Builds a **`semantic_text`** column: a readable text summary of each mission (name, agency, launch vehicle, launch site, outcome details, reference URL) that the embedding model works on.
- Saves `processed/space_missions_processed.csv`.
 
### 2. Embeddings + vector store (`embedding_pipeline.py`)
- Embeds `semantic_text` with **`all-MiniLM-L6-v2`** (384 dimensions).
- Saves the raw embeddings (`embeddings/mission_embeddings.npy`).
- Converts the embeddings to contiguous `float32`, builds a **FAISS `IndexFlatL2`**, and saves `vectorstore/mission_index.faiss`.
- **MLflow** logs the embedding model, document count and embedding dimension, and stores the FAISS index as an artifact (experiment `SpaceMissionRAG`).
 
### 3. Retrieval + generation (`hybrid_rag_test.ipynb`)
```python
def retrieve_documents(query, top_k=5):
    query_embedding = model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, top_k)
    return df.iloc[indices[0]][["Mission_Name", "Agency", "Mission_Outcome_Detail", "semantic_text"]]
```
The top-k `semantic_text` chunks are joined into the context and sent to **`gpt-4o-mini`** with a "space mission analyst" prompt.
 
### 4. Structured queries with DuckDB
The processed DataFrame is registered as an in-memory DuckDB table (`missions`), which allows exact SQL over the same data:
```sql
SELECT * FROM missions WHERE Agency LIKE '%NASA%' AND Status = 'Failed';
```
 
### 5. Hybrid router
```python
def hybrid_search(user_query):
    if 'count' in user_query.lower():
        return con.execute("SELECT COUNT(*) AS total_missions FROM missions").fetchdf()
    elif 'failed' in user_query.lower():
        return con.execute("SELECT * FROM missions WHERE Status = 'Failed'").fetchdf().head(10)
    else:
        return retrieve_documents(user_query)
```
 
| Test query | Route | Result |
|---|---|---|
| "how many missions are there in total count" | SQL | `total_missions = 10500` |
| "show me all failed missions" | SQL | 10 failed missions |
| "successful moon missions by NASA" | Vector | top 5 NASA moon missions → LLM summary |
 
### 6. SQLite + PDF reports
- `sql_pipeline.ipynb` persists the processed data to **SQLite** (`data/database/space_missions.db`, table `space_missions`).
- `PDFgeneration_pipeline.ipynb` uses **ReportLab** to create one PDF per country. Each has an introduction, a summary table (total, successful and failed missions) and a detail table per mission. These reports are a document source for PDF-based RAG.
 
### 7. API (`api_test.ipynb`)
```python
@app.get('/ask')
def ask_question(query: str):
    response = execute_agent(query)
    return {'query': query, 'response': str(response)}
```
 
---
 
## Getting Started
 
```bash
# 1. Create a virtual environment and install the dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
 
# 2. Set your OpenAI key (never commit it)
echo OPENAI_API_KEY=your_key_here > .env
 
# 3. Put the dataset at data/Space_Missions_Dataset.csv, then build the pipeline
python app/ingestion.py
python app/embedding_pipeline.py
 
# 4. Explore the hybrid RAG in the notebook
#    app/hybrid_rag_test.ipynb
 
# 5. Inspect the MLflow runs
mlflow ui
```
 
In the notebooks, create the OpenAI client from the environment:
```python
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()
client = OpenAI()   # reads OPENAI_API_KEY
```
 
---
 
## Dataset Note
The dataset is **synthetic**: 10,500 generated missions across 10 countries/regions, with 26 attributes (agency, program type, launch dates, vehicle, site, status, destination, objective, cost, partner agencies, failure reason and more). Mission names, outcomes and reference URLs are generated and don't describe real missions.
 
---
 
## Future Enhancements
- **Smarter routing**: move from keyword rules to **LLM-based intent routing** or a **text-to-SQL agent**, so more question types are handled automatically.
- **Richer embeddings**: add more structured attributes (status, launch date, country, destination, objective) to `semantic_text` to improve semantic matching.
- **Stricter grounding**: tighten the prompt so answers cite only the retrieved context, and return the source missions with each answer.
- **Multi-source retrieval**: extend `rag_engine` to chunk and index the generated country PDF reports, and query them together with SQLite.
- **Production API**: package the FastAPI service as a standalone module (`app/main.py`) with an agent layer, and add a one-command orchestration script.
- **User interface**: a **Streamlit** chat front end.
- **Evaluation**: measure retrieval quality (hit rate, MRR) and answer quality, and log the results to MLflow alongside the embedding runs.
 
---
 
## Tech Stack
**Python** · **Sentence-Transformers** · **FAISS** · **DuckDB** · **SQLite** · **OpenAI API** · **MLflow** · **FastAPI** · **ReportLab** · **pandas / NumPy**
 
