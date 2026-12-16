from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import faiss
import mlflow
import os

# ---------------------------------------------------
# Create required folders
# ---------------------------------------------------

os.makedirs("embeddings", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)
os.makedirs("mlruns", exist_ok=True)

# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------

df = pd.read_csv(
    "processed/space_missions_processed.csv"
)

print("Dataset Loaded Successfully")
print(df.head())

# ---------------------------------------------------
# Validate semantic_text column
# ---------------------------------------------------

if "semantic_text" not in df.columns:
    raise ValueError(
        "semantic_text column not found. "
        "Please create semantic_text in ingestion.py first."
    )

# Remove null values
df["semantic_text"] = df["semantic_text"].fillna("")

# ---------------------------------------------------
# Load embedding model
# ---------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded")

# ---------------------------------------------------
# Generate embeddings
# ---------------------------------------------------

embeddings = model.encode(
    df["semantic_text"].tolist(),
    show_progress_bar=True
)

print("Embeddings generated successfully")

# ---------------------------------------------------
# Save embeddings
# ---------------------------------------------------

np.save(
    "embeddings/mission_embeddings.npy",
    embeddings
)

print("Embeddings saved successfully")

print("Embeddings shape:", embeddings.shape)

# ---------------------------------------------------
# Convert embeddings to FAISS-compatible format
# ---------------------------------------------------

embedding_matrix = np.ascontiguousarray(
    np.array(embeddings, dtype=np.float32)
)

print("Embedding matrix converted")

print("Shape:", embedding_matrix.shape)
print("Datatype:", embedding_matrix.dtype)

# ---------------------------------------------------
# Create FAISS index
# ---------------------------------------------------

dimension = embedding_matrix.shape[1]

index = faiss.IndexFlatL2(dimension)

print("FAISS index created")

# ---------------------------------------------------
# Add embeddings to vector DB
# ---------------------------------------------------

index.add(embedding_matrix)

print("Embeddings added to FAISS index")

# ---------------------------------------------------
# Save vector database
# ---------------------------------------------------

faiss.write_index(
    index,
    "vectorstore/mission_index.faiss"
)

print("FAISS index saved successfully")

# ---------------------------------------------------
# MLflow Tracking
# being used to store every step, accuracy, etc...
# ---------------------------------------------------

mlflow.set_tracking_uri("file:./mlruns")

mlflow.set_experiment("SpaceMissionRAG")

with mlflow.start_run():

    mlflow.log_param(
        "embedding_model",
        "all-MiniLM-L6-v2"
    )

    mlflow.log_metric(
        "total_documents",
        len(df)
    )

    mlflow.log_metric(
        "embedding_dimension",
        dimension
    )

    mlflow.log_artifact(
        "vectorstore/mission_index.faiss"
    )

    print("MLflow tracking completed successfully")

print("Embedding pipeline completed successfully")