import streamlit as st
import os
from dotenv import load_dotenv
import tempfile

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- 1. LOAD CONFIGURATION FROM .ENV ---
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo") # Defaults to 3.5 if empty
BOT_PERSONALITY = os.getenv("BOT_PERSONALITY", "You are a helpful assistant.")

# --- 2. SET UP THE UI ---
st.set_page_config(page_title="My Custom PDF Bot", page_icon="🤖")
st.title("📚 Chat with your PDF")

# Check if API Key is configured
if not API_KEY or API_KEY == "sk-your-api-key-here":
    st.warning("⚠️ Warning: OpenAI API Key is not configured. Please open the `.env` file and paste your OpenAI API key.")

# --- 3. SIDEBAR: PDF UPLOAD & INGESTION ---
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload your PDF here", type="pdf")
    
    if st.button("Ingest & Process PDF"):
        if uploaded_file is not None and API_KEY and API_KEY != "sk-your-api-key-here":
            with st.spinner("Chunking and Embedding... Please wait."):
                
                # Save uploaded file temporarily so LangChain can read it
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                # Step A: Load the PDF
                loader = PyPDFLoader(temp_path)
                docs = loader.load()

                # Step B: Chunk the text (Split into smaller pieces)
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = text_splitter.split_documents(docs)

                # Step C: Embed and Store in Vector DB (Chroma)
                embeddings = OpenAIEmbeddings(openai_api_key=API_KEY)
                vector_store = Chroma.from_documents(chunks, embeddings)
                
                # Save the retriever to the app's memory (session state)
                st.session_state.retriever = vector_store.as_retriever()
                
                st.success("✅ PDF ingested successfully! You can now ask questions.")
        else:
            if not API_KEY or API_KEY == "sk-your-api-key-here":
                st.error("Please ensure your API Key is configured in the .env file.")
            else:
                st.error("Please upload a PDF file.")

# --- 4. MAIN CHAT INTERFACE ---
st.header("2. Ask Questions")

# Initialize chat history in memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("Ask a question about your PDF..."):
    
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI response
    with st.chat_message("assistant"):
        if "retriever" in st.session_state:
            # Setup the LLM using the model chosen in .env
            llm = ChatOpenAI(model_name=MODEL_NAME, openai_api_key=API_KEY, temperature=0.2)
            
            # Setup the prompt template using the personality from .env
            system_prompt = (
                BOT_PERSONALITY + 
                "\n\nContext:\n{context}"
            )
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])
            
            # Create the RAG chain
            question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
            rag_chain = create_retrieval_chain(st.session_state.retriever, question_answer_chain)
            
            # Get the answer
            response = rag_chain.invoke({"input": prompt})
            answer = response["answer"]
            
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            st.warning("Please upload and ingest a PDF first!")
