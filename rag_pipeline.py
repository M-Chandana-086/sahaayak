from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# Load data
def load_data():
    with open("data/sample.txt", "r") as f:
        return f.read().split("\n\n")

# Create DB
def create_db():
    texts = load_data()
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts)
    
    index = faiss.IndexFlatL2(len(embeddings[0]))
    index.add(np.array(embeddings))
    
    return index, texts, model

# Search
def search(query, index, texts, model):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb), k=1)
    return texts[I[0][0]]

# Generator
generator = pipeline("text2text-generation", model="google/flan-t5-base")

def generate_answer(context, query):
    prompt = f"Context: {context}\nQuestion: {query}"
    result = generator(prompt, max_length=100)
    return result[0]['generated_text']