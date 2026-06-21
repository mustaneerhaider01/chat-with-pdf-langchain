import tempfile
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Create temporary file with uploaded PDF file contents and load it.
def extract_text_from_pdf(uploaded_file: UploadedFile):
  with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
    temp_file.write(uploaded_file.read())
    temp_file_path = temp_file.name

  loader = PyPDFLoader(temp_file_path)
  docs = loader.load()

  return docs

# Chunk documents, embed it, and build a similarity search retriever.
def create_retriever_from_documents(docs: list[Document]):
  splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

  chunks = splitter.split_documents(docs)

  embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
  vector_store = FAISS.from_documents(chunks, embeddings)

  retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
  return retriever

# Join retrieved chunks into one context block for the LLM prompt.
def format_context(retrieved_docs: list[Document]):
  context = '\n\n'.join(doc.page_content for doc in retrieved_docs)
  return context

# Wire retriever + prompt + LLM into a chain that answers from transcript context.
def create_rag_chain(retriever: VectorStoreRetriever):
  llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

  prompt = PromptTemplate(
    template="""
      You are a helpful AI assistant.
      Use the context below to answer the user's question.
      If the answer is not available in the PDF context just say you don't know.
      Do not make up information.
      Do not answer from your own knowledge unless the answer is clearly supported by the PDF context.

      Context:
      {context}

      Question:
      {question}
    """,
    input_variables=['context', 'question']
  )

  # Fetch relevant context and pass the user question through in parallel
  parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_context),
    'question': RunnablePassthrough()
  })

  parser = StrOutputParser()

  main_chain = parallel_chain | prompt | llm | parser

  return main_chain

# Set page metadata and render the header.
def configure_page():
  st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄",
    layout="centered"
  )
  st.title("📄 Chat with PDF")
  st.text("Upload a PDF document and ask questions based on its content.")

# App entry point: load a video transcript or run the chat UI.
def main():
  configure_page()

  # Persist RAG pipeline and chat history across Streamlit reruns
  if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

  if "messages" not in st.session_state:
    st.session_state.messages = []

  # Phase 1: no PDF uploaded yet — show file uploader
  if st.session_state.rag_chain is None:
    uploaded_file = st.file_uploader(label="Upload your PDF", type=['PDF'])

    if uploaded_file is not None:
      if st.button("Process PDF"):
        with st.spinner('Preparing chatbot...'):
          documents = extract_text_from_pdf(uploaded_file)
          retriever = create_retriever_from_documents(documents)

          st.session_state.rag_chain = create_rag_chain(retriever)
          st.session_state.messages.append({
            "role": "assistant",
            "content": "PDF processed successfully. You can now ask questions about it."
          })

          st.rerun()
  # Phase 2: PDF ready — show chat history and accept questions
  else:
    st.success("PDF is ready. Start chatting below.")

    for message in st.session_state.messages:
      avatar = "🧑" if message['role'] == 'user' else "🤖"

      with st.chat_message(name=message['role'], avatar=avatar):
        st.write(message['content'])

    user_question = st.chat_input('Ask a question about the video...')

    if user_question:
      # 1. Save user's question
      st.session_state.messages.append({
        "role": "user",
        "content": user_question
      })

      # 2. Show user's question immediately
      with st.chat_message(name="user", avatar="🧑"):
        st.write(user_question)

      # 3. Generate and show AI answer
      with st.chat_message(name="assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
          answer = st.session_state.rag_chain.invoke(user_question)
          st.write(answer)

      # 4. Save AI answer after it has been generated
      st.session_state.messages.append({
        "role": "assistant",
        "content": answer
      })

main()