import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()
from langchain_community.embeddings import HuggingFaceEmbeddings





# -------------------------
# EMBEDDINGS
# -------------------------
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------
# VECTOR DATABASE
# -------------------------
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings_model,
)

# -------------------------
# RETRIEVAL
# -------------------------
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 100,
        "lambda_mult": 0.5
    }
)

# -------------------------
# LLM 
# -------------------------
llm = ChatMistralAI(
    mistral_api_key=os.getenv("MISTRAL_API_KEY"),
    model="mistral-large-2512",
)

# -------------------------
# PROMPT TEMPLATE
# -------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an AI assistant. Use only the provided context to answer. "
     "If you don't know, say Can't answer out of context."),
    
    ("user", "context: {context}\nquestion: {question}")
])

# -------------------------
# START CHAT LOOP
# -------------------------
print("RAG system initialized successfully!")
print("\n\nType 'exit' to exit")

while True:
    query = input("\nUSER : ")

    if query == "exit":
        print("Exiting... Goodbye!")
        break

    # Retrieve documents
    docs = retriever.invoke(query)

    # Build context
    context = "\n".join([doc.page_content for doc in docs])

    # Create prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Get response
    response = llm.invoke(final_prompt)

    print("\nAI :", response.content)

