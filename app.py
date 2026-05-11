import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.Client()

st.title("AI PDF Chat Assistant")
uploaded_file = st.file_uploader("Upload PDF")

if uploaded_file is not None:
    text = extract_text(uploaded_file)
    chunks = chunk_text(text)
    embeddings = model.encode(chunks)
    # Recreate collection to avoid duplicates
    try:
        client.delete_collection("pdf_chat")
    except:
        pass
    collection = client.create_collection("pdf_chat")
    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            embeddings=[embeddings[i].tolist()],
            ids=[str(i)]
        )
    st.success("PDF processed and indexed.")

question = st.text_input("Ask a question")

if question and 'collection' in locals():
    query_embedding = model.encode([question])
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3
    )
    response = ollama.chat(
        model='llama3',
        messages=[
            {
                'role': 'user',
                'content': f"""
                Context:
                {results['documents']}
                Question:
                {question}
                """
            }
        ]
    )
    answer = response['message']['content']
    st.write(answer)