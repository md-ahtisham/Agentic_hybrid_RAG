# -*- coding: utf-8 -*-
"""
Streamlit UI for Advanced Agentic RAG System with NVIDIA Components and Hybrid Retrieval

This Streamlit app provides a user-friendly interface for the advanced RAG system
that implements hybrid retrieval with NVIDIA components.
"""

import streamlit as st
import os
import asyncio
import getpass
import nest_asyncio
import chromadb
from typing import List, Optional
import tempfile
import time
from pathlib import Path

# Core LlamaIndex imports
from llama_index.core import SimpleDirectoryReader, Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.workflow import Context
from llama_index.core.schema import NodeWithScore
from llama_index.core import Settings

# Specialized imports for advanced components
from llama_index.embeddings.nvidia import NVIDIAEmbedding
from llama_index.postprocessor.nvidia_rerank import NVIDIARerank
from llama_index.llms.openrouter import OpenRouter
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore


# Enable nested asyncio for streamlit
nest_asyncio.apply()

# Page configuration
st.set_page_config(
    page_title="Advanced Agentic RAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

class AdvancedRAGSystem:
    """
    Advanced RAG System implementing two-phase architecture:
    Phase 1 (Ingestion): Document processing with dual indexing
    Phase 2 (Inference): Hybrid retrieval with reranking
    """

    def __init__(self):
        self.documents = None
        self.nodes = None
        self.vector_index = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.reranker = None
        self.query_engine = None
        self.agent_workflow = None
        self.context = None
        self.is_initialized = False

    def _setup_models(self, nvidia_api_key: str, openrouter_api_key: str):
        """Initialize embedding, LLM, and reranker models"""
        try:
            # Set environment variables
            os.environ["NVIDIA_API_KEY"] = nvidia_api_key
            
            # NVIDIA Embedding Model
            self.embed_model = NVIDIAEmbedding(
                model="nvidia/nv-embedqa-e5-v5",
                truncate="END"
            )

            # LLM for query generation and final responses
            self.llm = OpenRouter(
                model="deepseek/deepseek-chat-v3-0324:free",
                api_key=openrouter_api_key
            )

            # NVIDIA Reranker
            self.reranker = NVIDIARerank(
                model="nvidia/nv-rerankqa-mistral-4b-v3",
                top_n=3
            )

            # Set global settings
            Settings.embed_model = self.embed_model
            Settings.llm = self.llm

            return True
        except Exception as e:
            st.error(f"Error initializing models: {str(e)}")
            return False

    def ingest_documents(self, uploaded_files, progress_bar, status_text):
        """Phase 1: Document ingestion with dual indexing"""
        try:
            status_text.text("🔄 Starting Phase 1: Document Ingestion...")
            progress_bar.progress(0.1)

            # Step 1: Document Loading
            status_text.text("📚 Loading documents...")
            
            # Create temporary directory for uploaded files
            temp_dir = tempfile.mkdtemp()
            file_paths = []
            
            for uploaded_file in uploaded_files:
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.read())
                file_paths.append(temp_path)
            
            reader = SimpleDirectoryReader(input_files=file_paths)
            self.documents = reader.load_data()
            progress_bar.progress(0.2)
            
            # Step 2: Document Chunking & Splitting
            status_text.text("✂️ Chunking documents...")
            splitter = SentenceSplitter(chunk_size=700, chunk_overlap=180)
            self.nodes = splitter.get_nodes_from_documents(self.documents)
            progress_bar.progress(0.4)

            # Step 3: Dense Vector Index Creation
            status_text.text("🧠 Creating dense vector index...")
            
            # Create persistent ChromaDB
            db_path = "./streamlit_rag_chroma_db"
            if not os.path.exists(db_path):
                os.makedirs(db_path)
                
            db = chromadb.PersistentClient(path=db_path)
            chroma_collection = db.get_or_create_collection("streamlit_rag")
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # Create ingestion pipeline
            pipeline = IngestionPipeline(
                transformations=[
                    SentenceSplitter(chunk_size=700, chunk_overlap=180),
                    self.embed_model,
                ],
                vector_store=vector_store,
            )

            # Process documents through pipeline
            processed_nodes = pipeline.run(documents=self.documents)
            progress_bar.progress(0.7)

            # Create vector index
            self.vector_index = VectorStoreIndex.from_vector_store(
                vector_store,
                embed_model=self.embed_model
            )

            # Step 4: Sparse BM25 Index Creation
            status_text.text("🔍 Creating BM25 sparse index...")
            self.bm25_retriever = BM25Retriever.from_defaults(
                nodes=self.nodes,
                similarity_top_k=10
            )
            progress_bar.progress(0.9)

            status_text.text("✅ Phase 1 Complete: Dual indexing finished!")
            progress_bar.progress(1.0)
            
            return True, len(self.documents), len(self.nodes)
            
        except Exception as e:
            st.error(f"Error during ingestion: {str(e)}")
            return False, 0, 0

    def setup_hybrid_retrieval(self):
        """Phase 2: Setup hybrid retrieval system"""
        try:
            if not self.vector_index or not self.bm25_retriever:
                return False

            # Dense retriever
            dense_retriever = self.vector_index.as_retriever(similarity_top_k=10)

            # Create hybrid retriever
            self.hybrid_retriever = QueryFusionRetriever(
                [dense_retriever, self.bm25_retriever],
                similarity_top_k=10,
                num_queries=1,
                mode="reciprocal_rerank",
                use_async=True,
                verbose=False
            )

            # Create query engine with reranking
            self.query_engine = RetrieverQueryEngine.from_args(
                retriever=self.hybrid_retriever,
                node_postprocessors=[self.reranker],
                llm=self.llm,
                response_mode="tree_summarize"
            )

            return True
        except Exception as e:
            st.error(f"Error setting up hybrid retrieval: {str(e)}")
            return False

    def setup_agentic_workflow(self):
        """Setup the agentic workflow"""
        try:
            if not self.query_engine:
                return False

            query_engine_tool = QueryEngineTool.from_defaults(
                query_engine=self.query_engine,
                name="hybrid_retriever",
                description=(
                    "Advanced retrieval system that combines semantic vector search "
                    "and keyword-based BM25 search, followed by NVIDIA reranking to "
                    "find the most relevant documents for answering queries."
                ),
                return_direct=False,
            )

            self.agent_workflow = AgentWorkflow.from_tools_or_functions(
                [query_engine_tool],
                llm=self.llm,
                system_prompt=(
                    "You are an advanced AI assistant with access to a hybrid retrieval system. "
                    "This system combines semantic understanding with keyword matching and uses "
                    "state-of-the-art reranking to provide the most relevant information. "
                    "Provide comprehensive, accurate answers based on the retrieved context."
                )
            )

            # Initialize context for state management
            self.context = Context(self.agent_workflow)
            self.is_initialized = True
            return True
        except Exception as e:
            st.error(f"Error setting up agentic workflow: {str(e)}")
            return False

    async def query(self, user_query: str):
        """Execute a query through the complete system"""
        if not self.agent_workflow or not self.context:
            return None

        try:
            loop = asyncio.get_event_loop()
            response = await self.agent_workflow.run(
                user_msg=user_query,
                ctx=self.context
            )
            return response
        except Exception as e:
            st.error(f"Error processing query: {str(e)}")
            return None

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = AdvancedRAGSystem()
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'system_ready' not in st.session_state:
    st.session_state.system_ready = False

def main():
    st.title("🤖 Advanced Agentic RAG System")
    st.markdown("*Hybrid Retrieval with NVIDIA Components and LlamaIndex*")

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Keys
        st.subheader("API Keys")
        nvidia_api_key = st.text_input(
            "NVIDIA API Key", 
            type="password",
            help="Enter your NVIDIA API key (starts with nvapi-)"
        )
        
        openrouter_api_key = st.text_input(
            "OpenRouter API Key", 
            type="password",
            value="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",
            help="OpenRouter API key for LLM access"
        )

        # System Status
        st.subheader("📊 System Status")
        if st.session_state.system_ready:
            st.success("✅ System Ready")
            if hasattr(st.session_state.rag_system, 'documents') and st.session_state.rag_system.documents:
                st.info(f"📄 Documents: {len(st.session_state.rag_system.documents)}")
                st.info(f"📝 Chunks: {len(st.session_state.rag_system.nodes)}")
        else:
            st.warning("⚠️ System Not Ready")

        # Clear System
        if st.button("🔄 Reset System"):
            st.session_state.rag_system = AdvancedRAGSystem()
            st.session_state.chat_history = []
            st.session_state.system_ready = False
            st.rerun()

    # Main content area with tabs
    tab1, tab2, tab3 = st.tabs(["📚 Document Upload", "💬 Chat Interface", "ℹ️ System Info"])

    with tab1:
        st.header("📚 Document Ingestion")
        
        if not nvidia_api_key or not nvidia_api_key.startswith("nvapi-"):
            st.warning("⚠️ Please enter a valid NVIDIA API key in the sidebar to proceed.")
            return
        
        if not openrouter_api_key:
            st.warning("⚠️ Please enter an OpenRouter API key in the sidebar to proceed.")
            return

        # File upload
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            accept_multiple_files=True,
            type=['pdf'],
            help="Upload PDF documents to be processed by the RAG system"
        )

        if uploaded_files:
            st.write(f"📄 Selected {len(uploaded_files)} file(s):")
            for file in uploaded_files:
                st.write(f"• {file.name} ({file.size} bytes)")

            if st.button("🚀 Process Documents", type="primary"):
                # Initialize models first
                with st.spinner("Initializing models..."):
                    if st.session_state.rag_system._setup_models(nvidia_api_key, openrouter_api_key):
                        st.success("✅ Models initialized successfully")
                    else:
                        st.error("❌ Failed to initialize models")
                        return

                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()

                # Phase 1: Ingestion
                success, doc_count, chunk_count = st.session_state.rag_system.ingest_documents(
                    uploaded_files, progress_bar, status_text
                )

                if success:
                    # Phase 2: Setup hybrid retrieval
                    status_text.text("🔄 Setting up hybrid retrieval...")
                    if st.session_state.rag_system.setup_hybrid_retrieval():
                        status_text.text("✅ Hybrid retrieval configured")
                        
                        # Setup agentic workflow
                        status_text.text("🤖 Setting up agentic workflow...")
                        if st.session_state.rag_system.setup_agentic_workflow():
                            st.session_state.system_ready = True
                            st.success("✅ System fully initialized and ready!")
                            status_text.text("🎉 Ready for queries!")
                        else:
                            st.error("❌ Failed to setup agentic workflow")
                    else:
                        st.error("❌ Failed to setup hybrid retrieval")
                else:
                    st.error("❌ Document ingestion failed")

    with tab2:
        st.header("💬 Chat Interface")
        
        if not st.session_state.system_ready:
            st.warning("⚠️ Please upload and process documents first in the 'Document Upload' tab.")
        else:
            # Display chat history
            for i, (query, response) in enumerate(st.session_state.chat_history):
                with st.container():
                    st.markdown(f"**🧑‍💼 User:** {query}")
                    st.markdown(f"**🤖 Assistant:** {response}")
                    st.divider()

            # Chat input
            user_query = st.text_input("💭 Ask a question about your documents:", key="chat_input")
            
            col1, col2 = st.columns([1, 4])
            with col1:
                send_button = st.button("📤 Send", type="primary")
            with col2:
                clear_chat = st.button("🗑️ Clear Chat")

            if clear_chat:
                st.session_state.chat_history = []
                st.rerun()

            if send_button and user_query:
                with st.spinner("🔍 Processing your query..."):
                    try:
                        # Use the existing event loop
                        loop = asyncio.get_event_loop()
                        response = loop.run_until_complete(st.session_state.rag_system.query(user_query))
                        
                        if response:
                            st.session_state.chat_history.append((user_query, str(response)))
                            st.rerun()
                        else:
                            st.error("❌ Failed to process query")
                    except Exception as e:
                        st.error(f"Error processing query: {str(e)}")
    with tab3:
        st.header("ℹ️ System Information")
        
        if st.session_state.system_ready:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Configuration")
                config_info = {
                    "Embedding Model": "NVIDIA NV-Embed-QA",
                    "LLM": "OpenRouter DeepSeek Chat v3",
                    "Reranker": "NVIDIA nv-rerankqa-mistral-4b-v3",
                    "Dense Index": "ChromaDB with NVIDIA embeddings",
                    "Sparse Index": "BM25 retriever",
                    "Hybrid Strategy": "QueryFusionRetriever with reciprocal rerank"
                }
                
                for key, value in config_info.items():
                    st.write(f"**{key}:** {value}")
            
            with col2:
                st.subheader("📈 Statistics")
                if hasattr(st.session_state.rag_system, 'documents') and st.session_state.rag_system.documents:
                    stats_info = {
                        "Documents Loaded": len(st.session_state.rag_system.documents),
                        "Text Chunks": len(st.session_state.rag_system.nodes),
                        "Chat History": len(st.session_state.chat_history),
                        "System Status": "✅ Ready"
                    }
                    
                    for key, value in stats_info.items():
                        st.write(f"**{key}:** {value}")

            # System Architecture Diagram
            st.subheader("🏗️ System Architecture")
            st.markdown("""
            ```
            📄 Documents → 🔪 Chunking → 🧠 Dense Vector Index (NVIDIA Embeddings)
                                    ↓
            🔍 User Query → 🎯 Hybrid Retriever (Dense + BM25) → 📊 NVIDIA Reranker → 🤖 LLM Response
            ```
            """)
            
            # Performance Metrics
            st.subheader("⚡ Performance Features")
            features = [
                "✅ Semantic + Keyword Hybrid Search",
                "✅ NVIDIA State-of-the-art Reranking",
                "✅ Persistent Vector Storage",
                "✅ Conversational Context Management",
                "✅ Scalable Document Processing",
                "✅ Real-time Query Processing"
            ]
            
            for feature in features:
                st.write(feature)
        else:
            st.info("ℹ️ System information will be available after document processing is complete.")

if __name__ == "__main__":
    main()