# 📦 Imports
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFaceHub

# 🔐 Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")  # Set this in your .env

if not HF_TOKEN:
    st.error("❌ Missing Hugging Face token. Please set HF_TOKEN in `.env`")
    st.stop()

# ✅ Install required packages
# pip install pypdf streamlit langchain langchain-community chromadb sentence-transformers huggingface-hub

# 🎛️ Initialize Hugging Face LLM (public model)
llm = HuggingFaceHub(
    repo_id="bigscience/bloomz-560m",  # public instruction-tuned model
    huggingfacehub_api_token=HF_TOKEN,
    model_kwargs={"temperature": 0.2, "max_new_tokens": 512},
)

# 🚀 Streamlit UI
st.set_page_config(page_title="StudyMate - PDF Q&A", layout="wide")

# --- Header ---
st.markdown("<h1 style='text-align:center; color:#4B0082;'>📖 StudyMate: PDF Q&A Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#555;'>Upload a PDF and ask questions using Hugging Face LLM</p>", unsafe_allow_html=True)

# --- PDF Upload ---
uploaded_file = st.file_uploader("📂 Upload your PDF", type=["pdf"])

if uploaded_file:
    try:
        with st.spinner("🔍 Processing PDF..."):
            # Save temporarily
            pdf_path = f"temp_{uploaded_file.name}"
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.read())

            # Load PDF
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs_chunks = text_splitter.split_documents(documents)

            # Create embeddings + vector DB
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            vectorstore = Chroma.from_documents(documents=docs_chunks, embedding=embeddings)

            st.success("✅ PDF processed! Ask your questions below.")

            # --- Q&A function ---
            def ask_question(query):
                retriever = vectorstore.as_retriever()
                docs = retriever.get_relevant_documents(query)
                context = "\n\n".join([d.page_content for d in docs[:4]])
                prompt = f"""You are a helpful academic assistant. 
Answer the question using ONLY the context below. 
If unsure, say 'I don’t know'. 
Add inline citations like [page number].

Question: {query}
Context:
{context}

Answer:"""
                return llm(prompt)

            # --- Chat-like interface ---
            st.markdown("### 💬 Ask a Question")
            query = st.text_input("Type your question here...")
            if st.button("Ask"):
                if query:
                    with st.spinner("🤖 Generating answer..."):
                        try:
                            result = ask_question(query)
                            # Display Q&A in card style
                            st.markdown(f"""
                            <div style="
                                background-color:#f0f8ff; 
                                padding:15px; 
                                border-radius:10px; 
                                margin-bottom:10px;
                                box-shadow: 2px 2px 5px #888888;">
                                <strong>Q:</strong> {query}<br>
                                <strong>A:</strong> {result}
                            </div>
                            """, unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"⚠️ Error: {e}")
                else:
                    st.warning("⚠️ Please enter a question.")
    except Exception as e:
        st.error(f"⚠️ PDF processing failed: {e}")
else:
    st.info("📂 Please upload a PDF to begin.")

# --- Footer ---
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#888;'>Created by Sowmi, Sankar, Sanjay</p>", unsafe_allow_html=True)
