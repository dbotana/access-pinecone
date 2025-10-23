import streamlit as st
from openai import OpenAI
import os
import logging
import requests
import pandas as pd
from datetime import datetime, timedelta
from io import BytesIO
from typing import Dict
import hmac
import PyPDF2
from io import BytesIO
from pinecone_rag import PineconeRAG  
from bs4 import BeautifulSoup
# Import authentication module
from auth import check_password, get_api_key

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="ACCESS: AI-Curated Comprehensive Evidence Search System",
    page_icon="♿",
    layout="wide"
)

# Your existing configurations
DISABILITY_DATASETS = {
    "CDC Disability Datasets": "https://www.cdc.gov/dhds/datasets/index.html",
    "Cornell Disability Statistics": "https://www.disabilitystatistics.org/",
    "Bureau of Labor Statistics": "https://data.bls.gov/dataQuery/find?removeAll=1",
    "Bureau of Labor Statistics 2025 Labor Force Characteristics Summary": "https://www.bls.gov/news.release/pdf/disabl.pdf",
    "National Center for College Students with Disabilities": "https://nccsd.ici.umn.edu/clearinghouse/audience-specific-resources/researchers--policy-makers/stats-college-stds-with-disabilities",
    "NIH Resources for Researchers with Disabilities": "https://grants.nih.gov/new-to-nih/information-for/researchers/researchers-with-disabilities",
    "UNH Center for Research on Disability ADSC Compendium": "https://universitysystemnh.sharepoint.com/:u:/r/teams/IODPublicLinks/Shared%20Documents/Research%20on%20Disability%20Website%20Public%20Links/Compendium/2025%20ADSC%20HTML%20Docs/HTML-Full-Compendium.html?csf=1&web=1&e=qBfYO9",
    "UNH Institute on Disability Annual Report on People with Disabilities in America: 2025": "https://universitysystemnh.sharepoint.com/:u:/r/teams/IODPublicLinks/Shared%20Documents/Research%20on%20Disability%20Website%20Public%20Links/Compendium/2025%20ADSC%20HTML%20Docs/HTML-Full-Compendium.html?csf=1&web=1&e=qBfYO9"
}

DISABILITY_DATASETS_EXCEL = {
    "SSA Disability Data": {
        "url": "https://www.ssa.gov/disability/data/SSA-SA-MOWL.csv",
        "file_type": "csv"
    }
}

def initialize_session_state():
    """Initialize all session state variables."""
    defaults = {
        'chat_history': [],
        'datasets': {},
        'uploaded_pdfs': {},
        'system_initialized': False,
        'rag_system': None,
        'llm_model': 'gpt-5-nano',
    }
    
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value
def setup_pinecone_rag():
    """Setup the Pinecone RAG system"""
    try:
        # Get API keys from secrets and session state
        openai_api_key = get_api_key()  # Your existing function
        pinecone_api_key = st.session_state.get('pinecone_api_key')
        pinecone_index_name = st.session_state.get('pinecone_index_name')

        logger.info(f"Setting up Pinecone RAG with index: {pinecone_index_name}")

        if not all([openai_api_key, pinecone_api_key, pinecone_index_name]):
            missing = []
            if not openai_api_key:
                missing.append("OpenAI API key")
            if not pinecone_api_key:
                missing.append("Pinecone API key")
            if not pinecone_index_name:
                missing.append("Pinecone index name")

            error_msg = f"Missing required configuration: {', '.join(missing)}. Check secrets.toml"
            st.error(f"❌ {error_msg}")
            logger.error(error_msg)
            return False

        # Initialize Pinecone RAG system
        with st.spinner("Connecting to Pinecone and initializing RAG system..."):
            st.session_state.rag_system = PineconeRAG(
                openai_api_key=openai_api_key,
                pinecone_api_key=pinecone_api_key,
                pinecone_index_name=pinecone_index_name,
                embedding_model=st.session_state.get('embedding_model', 'text-embedding-3-small'),
                llm_model=st.session_state.get('llm_model', 'gpt-5-nano')
            )

        st.session_state.system_initialized = True
        st.success("✅ Connected to Pinecone RAG system successfully!")
        logger.info("Pinecone RAG system initialized successfully")
        return True

    except ValueError as ve:
        # Specific error from PineconeRAG initialization
        st.error(f"❌ Configuration Error: {str(ve)}")
        logger.error(f"Pinecone configuration error: {str(ve)}")
        return False
    except Exception as e:
        st.error(f"❌ Error connecting to Pinecone: {str(e)}")
        logger.error(f"Pinecone connection error: {str(e)}", exc_info=True)

        # Provide helpful troubleshooting tips
        with st.expander("🔍 Troubleshooting Tips"):
            st.markdown("""
            **Common Issues:**
            1. **Invalid API Key**: Check your Pinecone API key in secrets.toml
            2. **Wrong Index Name**: Verify the index name matches your Pinecone dashboard
            3. **Empty Index**: Ensure you've uploaded documents to your Pinecone index
            4. **Network Issues**: Check your internet connection
            5. **SDK Version**: Try running `pip install --upgrade pinecone-client`
            """)
        return False
    


@st.cache_data(ttl=3600)  # Cache for 1 hour
def fetch_dataset_texts():
    """Fetch text content from all dataset URLs."""
    texts = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    
    for name, url in DISABILITY_DATASETS.items():
        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            if url.endswith('.csv'):
                texts[name] = response.text[:5000]  # First 5k chars
            else:
                soup = BeautifulSoup(response.text, 'html.parser')
                paragraphs = soup.find_all('p')
                text_content = ' '.join(p.get_text(strip=True) for p in paragraphs)
                texts[name] = text_content[:5000]  # First 5k chars
                
        except Exception as e:
            texts[name] = f"Error fetching content: {e}"
    
    return texts

def extract_text_from_pdf(pdf_file):
    """Extract text content from uploaded PDF file."""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text_content = ""
        
        for page_num, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                text_content += f"\n--- Page {page_num + 1} ---\n{page_text}"
            except Exception as e:
                text_content += f"\n--- Page {page_num + 1} (Error: {str(e)}) ---\n"
        
        return text_content
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

def chunk_text(text, max_chars=4000):
    """Split text into chunks to fit within token limits."""
    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    words = text.split()
    current_chunk = ""
    
    for word in words:
        if len(current_chunk + " " + word) <= max_chars:
            current_chunk += (" " + word) if current_chunk else word
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = word
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

def process_uploaded_pdfs(uploaded_files):
    """Process multiple uploaded PDF files."""
    pdf_contents = {}
    
    for uploaded_file in uploaded_files:
        if uploaded_file.type == "application/pdf":
            with st.spinner(f"Processing {uploaded_file.name}..."):
                text_content = extract_text_from_pdf(uploaded_file)
                if text_content:
                    # Chunk the content to manage size
                    chunks = chunk_text(text_content, max_chars=3000)
                    pdf_contents[uploaded_file.name] = {
                        "content": text_content,
                        "chunks": chunks,
                        "upload_time": datetime.now(),
                        "size": len(text_content),
                        "pages": len(chunks)
                    }
    
    return pdf_contents

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    dot = sum(a*b for a, b in zip(vec1, vec2))
    norm1 = sum(a*a for a in vec1) ** 0.5
    norm2 = sum(b*b for b in vec2) ** 0.5
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0


def get_relevant_sources(prompt: str, api_key: str, top_k: int = 2):
    """Get most relevant dataset sources and PDF content for a given prompt."""
    # Get existing dataset texts
    texts = fetch_dataset_texts()
    
    # Add PDF content to searchable texts
    for pdf_name, pdf_data in st.session_state.get('uploaded_pdfs', {}).items():
        for i, chunk in enumerate(pdf_data['chunks']):
            chunk_name = f"{pdf_name} (Part {i+1})"
            texts[chunk_name] = chunk
    
    client = OpenAI(api_key=api_key)
    
    # Get prompt embedding
    prompt_response = client.embeddings.create(
        model="text-embedding-3-small", 
        input=prompt
    )
    prompt_embedding = prompt_response.data[0].embedding
    
    # Calculate similarities
    similarities = []
    for name, text in texts.items():
        if not text.startswith("Error"):
            text_response = client.embeddings.create(
                model="text-embedding-3-small", 
                input=text
            )
            text_embedding = text_response.data[0].embedding
            similarity = cosine_similarity(prompt_embedding, text_embedding)
            similarities.append((name, similarity, text))
    
    # Return top k most similar
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]

import bcrypt
import streamlit as st

def check_password():
    """Returns True if the user entered the correct password."""
    
    def password_entered():
        """Check if entered password matches the bcrypt hash in secrets."""
        entered_password = st.session_state["password"]
        stored_hash = st.secrets["app_password"]
        
        # Verify bcrypt hash
        if bcrypt.checkpw(entered_password.encode('utf-8'), stored_hash.encode('utf-8')):
            st.session_state["password_correct"] = True
            # Clear password from session for security
            del st.session_state["password"]
        else:
            st.session_state["password_correct"] = False

    # Return True if password already validated
    if st.session_state.get("password_correct", False):
        return True

    # Show password input
    st.text_input(
        "🔐 Enter Application Password", 
        type="password", 
        on_change=password_entered, 
        key="password",
        help="Enter the password to access ACCESS"
    )
    
    if "password_correct" in st.session_state and not st.session_state["password_correct"]:
        st.error("🚫 Incorrect password - please try again")
    
    return False


def get_api_key():
    """Get the OpenAI API key from secrets."""
    return st.secrets["openai_api_key"]

def display_chat_message(message: Dict, is_user: bool = True):
    """Display a chat message with enhanced source information including Pinecone."""
    role = "user" if is_user else "assistant"
    with st.chat_message(role):
        st.markdown(message.get('content', ''))
        
        if not is_user and 'sources' in message and message['sources']:
            with st.expander(f"📚 Smart Sources ({len(message['sources'])})", expanded=False):
                for source in message['sources']:
                    name = source.get('name', 'Unknown')
                    relevance = source.get('relevance', 'N/A')
                    source_type = source.get('type', 'dataset')
                    
                    if source_type == 'pinecone':
                        st.markdown(f"🔍 **{name}** (Pinecone - relevance: {relevance})")
                    elif source_type == 'pdf':
                        st.markdown(f"📄 **{name}** (PDF - relevance: {relevance})")
                    else:
                        url = source.get('url', '#')
                        st.markdown(f"🌐 **[{name}]({url})** (relevance: {relevance})")

@st.cache_data(ttl=3600)
def download_excel_file(url: str, filename: str) -> pd.DataFrame:
    """Download CSV file from URL and return as DataFrame."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        df = pd.read_csv(BytesIO(response.content))
        
        os.makedirs("data", exist_ok=True)
        df.to_excel(f"data/{filename}", index=False)
        
        return df
        
    except Exception as e:
        st.error(f"Error downloading {filename}: {str(e)}")
        logger.error(f"Download error: {str(e)}")
        return pd.DataFrame()


def generate_enhanced_response(prompt: str, model: str, api_key: str) -> dict:
    """Generate AI response with model-specific parameter handling & endpoint selection."""
    try:
        if not api_key:
            return {
                "content": "Please provide an OpenAI API key to enable AI responses.",
                "sources": []
            }

        client = OpenAI(api_key=api_key)
        
        # Get relevant sources
        relevant_sources = get_relevant_sources(prompt, api_key, top_k=3)
        
        # Build context
        context = "You are a disability science research assistant with access to uploaded documents and datasets."
        if relevant_sources:
            context += f"\n\nMost relevant sources for this query:"
            for item in relevant_sources:
                if len(item) == 3:
                    name, similarity, content = item
                    context += f"\n\n--- {name} (relevance: {similarity:.2f}) ---"
                    context += f"\n{content[:1000]}..."
                else:
                    name, similarity = item
                    context += f"\n- {name} (relevance: {similarity:.2f})"

        # Get model configuration
        config = get_model_config(model)
        
        # Prepare messages for chat models
        messages = [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt}
        ]
        
        # Handle different model types
        if config["endpoint"] == "responses":
            # For o4-mini-deep-research
            full_prompt = f"{context}\n\nUser Query: {prompt}"
            try:
                response = client.responses.create(
                    model=model,
                    prompt=full_prompt,
                    temperature=0.3 if config["supports_temperature"] else None,
                    **{config["token_parameter"]: 800}
                )
                content = response.choices[0].text
            except AttributeError:
                # Fallback to completions if responses endpoint doesn't exist
                response = client.completions.create(
                    model=model,
                    prompt=full_prompt,
                    temperature=0.3 if config["supports_temperature"] else None,
                    **{config["token_parameter"]: 800}
                )
                content = response.choices[0].text
        else:
            # For chat completion models
            request_params = {
                "model": model,
                "messages": messages,
                config["token_parameter"]: 800
            }
            
            # Only add temperature if supported
            if config["supports_temperature"]:
                request_params["temperature"] = 0.3
                
            response = client.chat.completions.create(**request_params)
            content = response.choices[0].message.content

        # Create sources list (rest of your existing code)
        sources = []
        for item in relevant_sources:
            if len(item) == 3:
                name, similarity, _ = item
            else:
                name, similarity = item
                
            if name in DISABILITY_DATASETS:
                sources.append({
                    "name": name,
                    "url": DISABILITY_DATASETS[name],
                    "relevance": f"{similarity:.2f}",
                    "type": "dataset"
                })
            elif any(pdf_name in name for pdf_name in st.session_state.get('uploaded_pdfs', {})):
                sources.append({
                    "name": name,
                    "url": "#uploaded_pdf",
                    "relevance": f"{similarity:.2f}",
                    "type": "pdf"
                })

        return {
            "content": content,
            "sources": sources
        }

    except Exception as e:
        return {
            "content": f"Error generating response: {str(e)}",
            "sources": []
        }

def get_model_config(model: str) -> dict:
    """Get configuration details for each model."""
    model_configs = {
        "gpt-5-nano": {
            "supports_temperature": True,
            "token_parameter": "max_completion_tokens",  # Updated
            "endpoint": "chat/completions",
            "description": "✅ Low-cost everyday use model"
        },
        "gpt-4o-mini-search-preview": {
            "supports_temperature": False,
            "token_parameter": "max_tokens",
            "endpoint": "chat/completions",
            "description": "🔍 Search-optimized for accessing the internet"
        },
        "o4-mini": {
            "supports_temperature": True,
            "token_parameter": "max_completion_tokens",
            "endpoint": "chat/completions",
            "description": "⚡ Reasoning model for complex questions"
        },
        "o4-mini-deep-research": {
            "supports_temperature": True,
            "token_parameter": "max_tokens",
            "endpoint": "responses",
            "description": "🔬 Research model for generating long outputs"
        }
    }
    
    return model_configs.get(model, {
        "supports_temperature": True,
        "token_parameter": "max_completion_tokens",  # Safe default
        "endpoint": "chat/completions",
        "description": "❓ Unknown model"
    })

def main():
    """Main application with simplified password-based authentication."""
    initialize_session_state()
    
    # Header
    st.title("♿ ACCESS: AI-Curated Comprehensive Evidence Search System")
    
    # Password protection - check first
    if not check_password():
        st.info("🔐 Please enter the password to access the application.")
        st.stop()
    
    # User is authenticated - show main application
    with st.sidebar:
        st.success("✅ Access Granted")
        
        # Logout button
        if st.button("🚪 Logout"):
            if "password_correct" in st.session_state:
                del st.session_state["password_correct"]
            st.rerun()
        
        st.markdown("---")
        st.subheader("🤖 Model Settings")

        # Model options with compatibility info
        model_options = ["gpt-5-nano", "o4-mini", "o4-mini-deep-research", "gpt-4o-mini-search-preview"]

        # Create selection with descriptions
        current_model = st.session_state.llm_model
        default_index = model_options.index(current_model) if current_model in model_options else 0

        selected_model = st.selectbox(
            "LLM Model", 
            model_options, 
            index=default_index,
            format_func=lambda x: f"{x}"
        )

        # Show model info
        if selected_model:
            config = get_model_config(selected_model)
            st.caption(config["description"])
            
            with st.expander("Model Details"):
                st.write(f"**Endpoint:** {config['endpoint']}")
                st.write(f"**Temperature:** {'✅ Supported' if config['supports_temperature'] else '❌ Not supported'}")
                st.write(f"**Token Parameter:** {config['token_parameter']}")

        st.session_state.llm_model = selected_model

        # API Key status
        st.markdown("---")
        st.subheader("🔍 Status")
        st.success("🔑 API Key Active (from secrets)")
        
        # Dataset management
        st.markdown("---")
        st.subheader("📊 Data Management")
        
        if st.button("📥 Load Sample Data"):
            with st.spinner("Loading disability data..."):
                for name, config in DISABILITY_DATASETS_EXCEL.items():
                    filename = f"{name.replace(' ', '_').lower()}.xlsx"
                    df = download_excel_file(config["url"], filename)
                    if not df.empty:
                        st.session_state.datasets[name] = {
                            "data": df,
                            "last_updated": datetime.now()
                        }
                st.success("✅ Sample data loaded!")
                st.rerun()
        # pdf upload
        st.markdown("---")
        st.subheader("📄 PDF Upload")

        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload PDF files to add to your chat context"
        )

        if uploaded_files:
            if st.button("📤 Process Uploaded PDFs"):
                with st.spinner("Processing PDFs..."):
                    new_pdfs = process_uploaded_pdfs(uploaded_files)
                    
                    # Update session state
                    if 'uploaded_pdfs' not in st.session_state:
                        st.session_state.uploaded_pdfs = {}
                    st.session_state.uploaded_pdfs.update(new_pdfs)
                    
                    if new_pdfs:
                        st.success(f"✅ Processed {len(new_pdfs)} PDF(s)")
                        st.rerun()
                    else:
                        st.error("❌ No valid PDFs found")

        # Show uploaded PDFs status
        if st.session_state.get('uploaded_pdfs'):
            st.write("**Uploaded PDFs:**")
            
            for pdf_name, pdf_data in st.session_state.uploaded_pdfs.items():
                with st.expander(f"📄 {pdf_name}"):
                    st.write(f"**Size:** {pdf_data['size']:,} characters")
                    st.write(f"**Pages/Chunks:** {pdf_data['pages']}")
                    st.write(f"**Uploaded:** {pdf_data['upload_time'].strftime('%Y-%m-%d %H:%M')}")
                    
                    # Preview first chunk
                    if st.checkbox(f"Preview", key=f"preview_pdf_{pdf_name}"):
                        st.text_area(
                            "Content Preview",
                            pdf_data['chunks'][0][:500] + "..." if len(pdf_data['chunks'][0]) > 500 else pdf_data['chunks'][0],
                            height=150,
                            key=f"preview_content_{pdf_name}"
                        )
                    
                    # Remove PDF button
                    if st.button(f"🗑️ Remove", key=f"remove_{pdf_name}"):
                        del st.session_state.uploaded_pdfs[pdf_name]
                        st.rerun()

            # Clear all PDFs button
            if st.button("🗑️ Clear All PDFs"):
                st.session_state.uploaded_pdfs = {}
                st.rerun()
        else:
            st.info("No PDFs uploaded yet")
        # Add to your sidebar configuration section
        st.sidebar.subheader("🔧 Pinecone Configuration")

        # Get Pinecone credentials from secrets
        try:
            pinecone_api_key = st.secrets["pinecone_api_key"]
            pinecone_index_name = st.secrets["pinecone_index_name"] 
            pinecone_environment = st.secrets["pinecone_environment"]
            
            # Store in session state
            st.session_state.pinecone_api_key = pinecone_api_key
            st.session_state.pinecone_index_name = pinecone_index_name
            st.session_state.pinecone_environment = pinecone_environment
            
            # Show status instead of inputs
            st.sidebar.success("✅ Pinecone credentials loaded")
            st.sidebar.write(f"**Index:** {pinecone_index_name}")
            st.sidebar.write(f"**Environment:** {pinecone_environment}")
            
        except KeyError as e:
            st.sidebar.error(f"❌ Missing Pinecone secret: {e}")
            st.sidebar.info("Add Pinecone credentials to secrets.toml")

        # Initialize system button
        if not st.session_state.system_initialized:
            if st.button("🚀 Connect to Pinecone RAG System", type="primary"):
                setup_pinecone_rag()
        else:
            st.success("✅ Pinecone RAG System Connected")

            # Add diagnostics button
            if st.button("🔍 View Pinecone Diagnostics"):
                with st.spinner("Running diagnostics..."):
                    try:
                        rag_system = st.session_state.rag_system
                        stats = rag_system.index.describe_index_stats()

                        st.write("**Pinecone Index Statistics:**")
                        st.json({
                            "total_vectors": stats.get('total_vector_count', 0),
                            "dimension": stats.get('dimension', 'unknown'),
                            "namespaces": stats.get('namespaces', {}),
                            "index_fullness": stats.get('index_fullness', 0)
                        })

                        # Test query
                        st.write("**Test Query:**")
                        test_docs = rag_system.search_documents("disability research", top_k=3)
                        if test_docs:
                            st.success(f"✅ Found {len(test_docs)} test documents")
                            for i, doc in enumerate(test_docs[:3]):
                                st.write(f"{i+1}. Score: {doc['score']:.3f} - {doc['source']['file_name']}")
                        else:
                            st.warning("⚠️ No documents found in test query. Your index might be empty.")

                    except Exception as e:
                        st.error(f"Diagnostic error: {str(e)}")
                        logger.error(f"Diagnostic error: {e}", exc_info=True)


        # Show dataset status
        if st.session_state.datasets:
            st.write("**Loaded Datasets:**")
            for name, info in st.session_state.datasets.items():
                df = info['data']
                st.write(f"• {name}: {len(df)} records")
        # Simple status check:
        st.subheader("🧠 Smart Source Analysis")

        if st.button("🔄 Test Source Retrieval"):
            with st.spinner("Testing source analysis..."):
                try:
                    texts = fetch_dataset_texts()
                    successful = sum(1 for text in texts.values() if not text.startswith("Error"))
                    st.success(f"✅ Successfully analyzed {successful}/{len(texts)} sources")
                    
                    with st.expander("Source Status"):
                        for name, text in texts.items():
                            if text.startswith("Error"):
                                st.error(f"❌ {name}: Failed to fetch")
                            else:
                                st.success(f"✅ {name}: {len(text)} characters")
                except Exception as e:
                    st.error(f"❌ Error: {e}")


    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Chat")
        
        # Display chat history
        for message in st.session_state.chat_history:
            display_chat_message(message, message.get('role') == 'user')
        
        # Chat input - API key automatically retrieved from secrets
        if prompt := st.chat_input("Ask about disability research..."):
            # Add user message
            user_message = {"role": "user", "content": prompt}
            st.session_state.chat_history.append(user_message)
            display_chat_message(user_message, is_user=True)

            with st.spinner("🤔 Thinking..."):
                # Use Pinecone RAG if available, otherwise fall back to original method
                if st.session_state.system_initialized and st.session_state.rag_system:
                    # Use Pinecone RAG system
                    logger.info(f"Using Pinecone RAG for query: {prompt}")
                    rag_response = st.session_state.rag_system.chat(
                        prompt,
                        chat_history=st.session_state.chat_history[:-1],  # Exclude current user message
                        top_k=20
                    )

                    # Check if we got documents back
                    num_sources = rag_response.get("total_documents", 0)
                    if num_sources == 0:
                        logger.warning("No documents retrieved from Pinecone")
                        # Add a note to the response
                        rag_response["response"] = (
                            "⚠️ **Note:** No relevant research papers were found in the Pinecone database for this query. "
                            "This might mean:\n"
                            "1. Your Pinecone index is empty (no papers uploaded yet)\n"
                            "2. The query doesn't match any indexed content\n"
                            "3. There's a namespace mismatch\n\n"
                            f"{rag_response['response']}"
                        )

                    # Format response to match expected structure
                    response = {
                        "content": rag_response["response"],
                        "sources": [
                            {
                                "name": f"{source['file_name']} (Chunk {source['chunk']})",
                                "url": "#pinecone_document",
                                "relevance": f"{source.get('score', 0):.2f}",
                                "type": "pinecone"
                            }
                            for source in rag_response.get("sources", [])
                        ]
                    }
                    logger.info(f"Retrieved {num_sources} documents from Pinecone")
                else:
                    # Fall back to original method
                    logger.info("Pinecone RAG not initialized, using fallback method")
                    api_key = get_api_key()
                    response = generate_enhanced_response(
                        prompt,
                        st.session_state.llm_model,
                        api_key
                    )                
                assistant_message = {
                    "role": "assistant",
                    "content": response["content"],
                    "sources": response.get("sources", [])
                }
                st.session_state.chat_history.append(assistant_message)
                display_chat_message(assistant_message, is_user=False)
            
            st.rerun()
            
        # Quick action buttons
        st.subheader("🎯 Quick Questions")
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            if st.button("📊 Employment Stats"):
                prompt = "Find specific statistics comparing the employment rates of people with disabilities compared to peers without disabilities"
                user_message = {"role": "user", "content": prompt}
                st.session_state.chat_history.append(user_message)
                st.rerun()
        
        with col_b:
            if st.button("📋 Graduation stats"):
                prompt = "Find specific statistics comparing the proportion of people with disabilities who have a bachelor's degree compared to peers without disabilities"
                user_message = {"role": "user", "content": prompt}
                st.session_state.chat_history.append(user_message)
                st.rerun()
                
        with col_c:
            if st.button("📋 Data Sources"):
                prompt = "What disability datasets are available?"
                user_message = {"role": "user", "content": prompt}
                st.session_state.chat_history.append(user_message)
                st.rerun()
    
    with col2:
        st.header("📈 Data Overview")
        
        if st.session_state.datasets:
            for name, info in st.session_state.datasets.items():
                df = info['data']
                
                with st.expander(f"📋 {name}"):
                    st.write(f"**Records:** {len(df):,}")
                    st.write(f"**Columns:** {len(df.columns)}")
                    
                    if st.checkbox(f"Preview {name}", key=f"preview_{name}"):
                        st.dataframe(df.head())
                    
                    # Download option
                    csv = df.to_csv(index=False)
                    st.download_button(
                        f"📥 Download {name}",
                        csv,
                        file_name=f"{name.replace(' ', '_').lower()}.csv",
                        mime="text/csv",
                        key=f"download_{name}"
                    )
        else:
            st.info("Click 'Load Sample Data' to get started with disability datasets.")
            
            st.subheader("📚 Available Sources")
            for name, url in DISABILITY_DATASETS.items():
                st.markdown(f"• **[{name}]({url})**")

if __name__ == "__main__":
    main()