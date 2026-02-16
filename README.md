# Agentic RAG for Dummies

## Overview
This project demonstrates a minimal implementation of an Agentic Retrieval-Augmented Generation (Agentic RAG) system using LangGraph. The system combines document retrieval, reasoning, and language generation to answer questions from PDF-based knowledge sources.

Unlike traditional RAG pipelines that follow a fixed retrieve-then-generate workflow, this agentic system dynamically decides how to retrieve and process information to produce better responses.

## Features
- Agentic RAG workflow using LangGraph
- Hybrid retrieval (dense + sparse embeddings)
- Parent–child document chunking
- PDF to Markdown conversion pipeline
- Vector database using Qdrant
- Multi-LLM support
- Simple chatbot interface

## Project Workflow
1. Convert PDF documents to Markdown
2. Split documents using hierarchical chunking
3. Store embeddings in vector database
4. Agent retrieves relevant context
5. LLM generates context-aware response

## Technologies Used
- Python
- LangGraph
- LangChain
- Qdrant Vector Database
- HuggingFace Embeddings
- Ollama / LLM models


## What is Agentic RAG?
Agentic RAG is an advanced version of Retrieval-Augmented Generation where AI agents dynamically decide how to retrieve information and reason about it before generating responses. :contentReference[oaicite:1]{index=1}  

This improves flexibility and accuracy compared to traditional RAG systems.

## Future Improvements
- Multi-document knowledge base
- Web interface deployment
- Multi-agent orchestration
- Streaming responses



Clone the repository:

