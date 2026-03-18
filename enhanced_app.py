import streamlit as st
import requests
from bs4 import BeautifulSoup
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
import re
import time
from urllib.parse import urlparse

# Page configuration
st.set_page_config(
    page_title="AI Article Summarizer",
    page_icon="📄",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .summary-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .error-box {
        background-color: #ffebee;
        border: 1px solid #f44336;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #e8f5e8;
        border: 1px solid #4caf50;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def is_valid_url(url):
    """Validate URL format."""
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except:
        return False

def extract_article_content(url):
    """Extract clean text content from a web article."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()

        # Try multiple selectors for main content
        content_selectors = [
            'article',
            '[class*="content"]',
            '[class*="article"]',
            '[class*="post"]',
            'main',
            '.entry-content',
            '.post-content',
            '#content'
        ]

        content = None
        for selector in content_selectors:
            try:
                if selector.startswith('.'):
                    content = soup.find(class_=re.compile(selector[1:]))
                elif selector.startswith('#'):
                    content = soup.find(id=selector[1:])
                else:
                    content = soup.find(selector)
                if content:
                    break
            except:
                continue

        if not content:
            content = soup.body or soup

        # Extract text and clean it
        text = content.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]+', '', text)

        # Remove common noise patterns
        text = re.sub(r'Advertisement|Subscribe|Follow us|Share|Tweet|Pin|Email', '', text, flags=re.IGNORECASE)

        # Ensure minimum content length
        if len(text) < 200:
            st.error("Article content appears to be too short. Please try a different URL.")
            return None

        return text[:10000]  # Increased limit for better summaries

    except requests.exceptions.RequestException as e:
        st.error(f"Network error: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Error extracting content: {str(e)}")
        return None

@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer(model_name):
    """Load model and tokenizer once and cache them for the Streamlit session."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer


def chunk_text(text, chunk_size=4000, overlap=200):
    """Split long text into overlapping chunks for summarization."""
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def summarize_text(text, model_name, max_length, min_length):
    """Summarize text using the specified seq2seq model."""
    try:
        model, tokenizer = load_model_and_tokenizer(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        # Chunk text to avoid token limits
        chunks = chunk_text(text, chunk_size=4000, overlap=200)
        summaries = []

        for chunk in chunks:
            if not chunk.strip():
                continue

            inputs = tokenizer(
                chunk,
                return_tensors="pt",
                truncation=True,
                max_length=tokenizer.model_max_length,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

            summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
            summaries.append(summary)

        return " ".join(summaries)

    except Exception as e:
        st.error(f"Error during summarization: {str(e)}")
        return None

def main():
    st.markdown('<h1 class="main-header">📄 AI Article Summarizer</h1>', unsafe_allow_html=True)
    st.markdown("Transform any article into a concise summary using advanced AI models")

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Model selection
        model_options = {
            "facebook/bart-large-cnn": "Facebook BART (High Quality)",
            "t5-small": "T5 Small (Fast)",
            "t5-base": "T5 Base (Balanced)"
        }

        selected_model = st.selectbox("Choose AI Model", list(model_options.keys()),
                                      format_func=lambda x: model_options[x])

        # Summary length controls
        st.subheader("Summary Length")
        min_length = st.slider("Minimum Length", 30, 100, 50)
        max_length = st.slider("Maximum Length", 100, 300, 150)

        if min_length >= max_length:
            st.error("Minimum length must be less than maximum length")
            return

        # GPU status
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            st.success("🚀 GPU acceleration available")
        else:
            st.info("💻 Using CPU processing")

        # Model info
        st.subheader("Model Information")
        model_info = {
            "facebook/bart-large-cnn": "Best for news articles, high quality summaries",
            "t5-small": "Fast processing, good for quick summaries",
            "t5-base": "Balanced quality and speed"
        }
        st.info(model_info[selected_model])

    # Main content
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Article URL")
        url = st.text_input("Enter article URL:", placeholder="https://example.com/article",
                           label_visibility="collapsed")

        # URL validation
        if url and not is_valid_url(url):
            st.error("Please enter a valid URL starting with http:// or https://")

        if st.button("🚀 Summarize Article", type="primary", use_container_width=True):
            if not url:
                st.error("Please enter a URL")
                return

            if not is_valid_url(url):
                st.error("Please enter a valid URL")
                return

            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()

            # Step 1: Extract content
            status_text.text("🔍 Extracting article content...")
            progress_bar.progress(25)
            time.sleep(0.5)

            article_text = extract_article_content(url)

            if not article_text:
                progress_bar.empty()
                status_text.empty()
                return

            progress_bar.progress(50)
            status_text.text("✅ Content extracted successfully")

            # Step 2: Generate summary
            status_text.text("🤖 Generating AI summary...")
            progress_bar.progress(75)
            time.sleep(0.5)

            summary = summarize_text(article_text, selected_model, max_length, min_length)

            progress_bar.progress(100)
            status_text.text("🎉 Summary generated!")

            if summary:
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()

                # Display results
                st.markdown("### 🤖 AI Summary")
                st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

                # Metrics
                st.markdown("### 📊 Summary Statistics")
                col_a, col_b, col_c = st.columns(3)

                with col_a:
                    st.metric("Original Length", f"{len(article_text)} chars")

                with col_b:
                    st.metric("Summary Length", f"{len(summary)} chars")

                with col_c:
                    compression = round((1 - len(summary)/len(article_text)) * 100, 1)
                    st.metric("Compression", f"{compression}%")

                # Copy button (using session state)
                if st.button("📋 Copy Summary"):
                    st.code(summary, language=None)
                    st.success("Summary copied to clipboard!")

    with col2:
        st.markdown("### 📋 How it Works")
        st.markdown("""
        1. **Input URL**: Enter any article URL
        2. **Content Extraction**: AI scrapes and cleans article text
        3. **AI Summarization**: Advanced models generate concise summaries
        4. **Output**: Get intelligent summaries instantly
        """)

        st.markdown("### 🧠 AI Models")
        st.markdown("""
        - **BART**: Best for news articles
        - **T5 Small**: Fast processing
        - **T5 Base**: Balanced quality/speed
        """)

        # Sample URLs
        st.markdown("### 🔗 Try These Examples")
        sample_urls = [
            "https://en.wikipedia.org/wiki/Artificial_intelligence",
            "https://techcrunch.com/2024/01/15/openai-gpt-4-turbo/",
            "https://www.bbc.com/news/technology"
        ]

        for sample_url in sample_urls:
            if st.button(f"📄 {urlparse(sample_url).netloc}", key=sample_url):
                st.session_state.url = sample_url
                st.rerun()

if __name__ == "__main__":
    main()