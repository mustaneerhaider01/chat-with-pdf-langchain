# Chat with PDF - RAG App

An AI-powered PDF chatbot that allows users to upload a PDF file and ask questions based on its content using Retrieval-Augmented Generation (RAG).

The app provides a simple Streamlit interface where users can upload a PDF, process the document, and interact with it through a chatbot-style interface.

## Features

- Upload PDF files through a Streamlit file uploader
- Extract text from uploaded PDFs
- Split PDF content into smaller chunks
- Generate embeddings for document chunks
- Store document embeddings in a FAISS vector store
- Retrieve relevant document context based on user questions
- Generate answers using GPT-4o
- RAG pipeline powered by LangChain
- Interactive chat interface with user and AI messages
- Chat history managed using Streamlit session state

## Tech Stack

- Python
- Streamlit
- LangChain
- OpenAI / GPT-4o-mini
- FAISS
- PyPDF

## Project Structure

```bash
chat-with-pdf/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```
