# AI Research Assistant (Tabular RAG System)

A tabular Retrieval-Augmented Generation (RAG) research assistant for semantic search and question answering over 7,700+ arXiv AI research papers.

Built with **LangChain**, **ChromaDB**, and **Llama-3 via Groq**, the system processes structured academic metadata, retrieves relevant paper abstracts, and generates answers with citations through a **Gradio** web interface.

## Features

- **Tabular document ingestion:** Parses structured CSV metadata, including authors, titles, publication dates, abstracts, and source URLs.
- **Metadata-enriched search:** Pairs abstract text with source metadata using LangChain `Document` objects.
- **Semantic chunking and indexing:** Splits abstracts into contextual chunks with `RecursiveCharacterTextSplitter`.
- **Vector storage:** Stores embeddings in ChromaDB for similarity search.
- **Source-grounded generation:** Instructs the model to answer from retrieved context and cite the paper title, authors, and source URL.
- **Interactive dashboard:** Provides dataset ingestion and querying through Gradio.

## Tech Stack

- **Framework:** LangChain
- **Vector store:** ChromaDB
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (Sentence Transformers)
- **LLM:** Llama-3 via the Groq API
- **Data processing:** Pandas
- **User interface:** Gradio

## Interface Preview

<img width="600" height="400" alt="AI Research Assistant interface" src="https://github.com/user-attachments/assets/7e6c2809-4cee-4415-9481-f6e35f6410e3" />

## Installation & Setup

1. **Clone the repository:**

   ```bash
   git clone https://github.com/Intsaar/AI-Research-Assistant-RAG.git
   cd AI-Research-Assistant-RAG
   ```

2. **Install dependencies:**

   ```bash
   pip install langchain langchain-community langchain-groq chromadb sentence-transformers gradio python-dotenv pandas
   ```

3. **Configure the environment:**

   Create a `.env` file in the project root and add your Groq API key:

   ```text
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Launch the dashboard:**

   ```bash
   python app.py
   ```

## Future Roadmap

A planned evaluation milestone is to assess the RAG pipeline for context relevance, faithfulness to retrieved sources, and answer relevance.
