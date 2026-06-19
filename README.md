# KnowledgeGPT

KnowledgeGPT is a Retrieval-Augmented Generation (RAG) powered document question-answering system that enables users to upload PDF documents and receive accurate, context-aware answers using Large Language Models (LLMs). The system combines semantic search, vector databases, and AI-powered response generation to provide reliable information retrieval while minimizing hallucinations.

## Overview

Traditional Large Language Models may generate inaccurate or hallucinated responses when they lack domain-specific knowledge. KnowledgeGPT addresses this challenge by implementing Retrieval-Augmented Generation (RAG), where relevant information is first retrieved from uploaded documents and then provided as context to the language model for answer generation.

This approach ensures that responses are grounded in the document content and remain relevant to the user's query.

## Features

- Upload and process PDF documents
- Automatic text extraction and preprocessing
- Intelligent document chunking
- Embedding generation using Sentence Transformers
- Semantic similarity search using ChromaDB
- Context-aware response generation using Llama 3
- Fast and interactive question-answering interface
- Reduced hallucination through retrieval-based generation

## System Architecture

1. User uploads PDF document
2. Text is extracted from the document
3. Content is divided into meaningful chunks
4. Embeddings are generated for each chunk
5. Embeddings are stored in ChromaDB
6. User submits a query
7. Relevant chunks are retrieved using semantic search
8. Retrieved context is sent to the LLM
9. LLM generates an accurate response
10. Answer is displayed to the user

## Tech Stack

### Frontend

- React.js
- HTML
- CSS
- JavaScript

### Backend

- FastAPI
- Python

### AI & Machine Learning

- LlamaIndex
- Sentence Transformers
- Ollama
- Llama 3

### Database

- ChromaDB (Vector Database)

### Development Tools

- Git
- GitHub

## Project Structure

```text
KnowledgeGPT/
│
├── frontend/
│   ├── public/
│   └── src/
│
├── backend/
│   ├── main.py
│   ├── rag_pipeline.py
│   └── requirements.txt
│
├── README.md
└── .gitignore
```

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/knowledgegpt.git
cd knowledgegpt
```

### Backend Setup

```bash
cd backend

python -m venv venv

# Windows
venv\Scripts\activate

pip install -r requirements.txt

uvicorn main:app --reload
```

### Frontend Setup

```bash
cd frontend

npm install

npm start
```

## Usage

1. Start the FastAPI backend server.
2. Start the React frontend application.
3. Upload a PDF document.
4. Ask questions related to the uploaded document.
5. Receive context-aware answers generated using Retrieval-Augmented Generation.

## Example Use Cases

- College Information Assistant
- Academic Question Answering
- Policy Document Search
- Research Paper Assistant
- Knowledge Management Systems
- Enterprise Document Intelligence

## Future Enhancements

- Multiple document support
- User authentication
- Chat history
- Cloud deployment
- Multi-language support
- Advanced document analytics
- Role-based access control

## Benefits

- Accurate document-grounded responses
- Reduced hallucination compared to traditional chatbots
- Efficient semantic information retrieval
- Scalable architecture
- Easy integration with different domains

## Author

Monashree S

Bachelor of Engineering (Computer Science and Engineering)

Cambridge Institute of Technology, Bangalore

## License

This project is developed for educational and research purposes.
