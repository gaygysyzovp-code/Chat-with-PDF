import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

# IMPORTANT: We use the 'classic' path here because you installed langchain-classic
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# .env we sazlamalar
load_dotenv()
BASE_URL = "https://models.inference.ai.azure.com"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)

        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=GITHUB_TOKEN,
            base_url=BASE_URL
        )
        
        # ÜNS BERIŇ: Ähli bölekleri birbada däl-de, 50-50 ugradýarys (Batch processing)
        batch_size = 50
        vectorstore = None
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            if vectorstore is None:
                vectorstore = FAISS.from_documents(batch, embeddings)
            else:
                vectorstore.add_documents(batch)
        
        return vectorstore

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def ask_question(vectorstore, query):
    """
    Takes a vector store and a user query, then returns an AI-generated answer.
    """
    # Initialize the LLM (GPT-4o)
    llm = ChatOpenAI(
        model="gpt-4o",
        api_key=GITHUB_TOKEN,
        base_url=BASE_URL
    )

    # Define the professional system prompt
    system_prompt = (
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, based on the provided context, "
        "just say that you don't know. Do not make up information."
        "\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Build the retrieval chain
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
    
    # Execute the chain and return the full result
    return retrieval_chain.invoke({"input": query})