import os
import chromadb
from chromadb.utils import embedding_functions

chroma_client = chromadb.PersistentClient(path="./chroma_db")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

try:
    chroma_client.delete_collection(name="support_corpus")
    print("Old corrupted database cleared.")
except Exception:
    pass

collection = chroma_client.create_collection(name="support_corpus", embedding_function=sentence_transformer_ef)

target_corpuses = [
    "claude_support_corpus", 
    "hackerrank_support_corpus", 
    "visa_support_corpus"
]

data_dir = "data"
documents = []
metadatas = []
ids = []
chunk_id = 0

if not os.path.exists(data_dir):
    print(f"Error: Could not find the '{data_dir}' folder.")
    exit()
for filename in os.listdir(data_dir):
    if any(target in filename for target in target_corpuses) and not filename.endswith(".csv"):
        filepath = os.path.join(data_dir, filename)
        print(f" -> Ingesting: {filename}...")
        
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
            chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
            
            for chunk in chunks:
                documents.append(chunk)
                metadatas.append({"source": filename})
                ids.append(f"chunk_{chunk_id}")
                chunk_id += 1

if documents:
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"\nSuccess! Added {len(documents)} high-quality rules from your corpuses to the vector database.")