import streamlit as st
import requests
from bs4 import BeautifulSoup
from transformers import pipeline
import torch
import re

# Page configuration
st.set_page_config(
    page_title="AI Article Summarizer",
    page_icon="📄",
    layout="wide"
)

def extract_article_content(url):
    """Extract clean text content from a web article."""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()

        # Try to find main content
        content = soup.find('article') or soup.find(class_=re.compile(r'content|article|post'))
        if not content:
            content = soup.body or soup

        text = content.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]+', '', text)

        return text[:8000]  # Limit for processing

    except Exception as e:
        st.error(f"Error extracting content: {str(e)}")
        return None

def summarize_text(text, model_name):
    """Summarize text using specified model."""
    try:
        device = 0 if torch.cuda.is_available() else -1
        summarizer = pipeline("summarization", model=model_name, device=device)

        summary = summarizer(text, max_length=150, min_length=30, do_sample=False)
        return summary[0]['summary_text']
    except Exception as e:
        st.error(f"Error during summarization: {str(e)}")
        return None

def main():
    st.title("📄 AI Article Summarizer")
    st.markdown("Transform any article into a concise summary using AI")

    # Model selection
    model_options = {
        "facebook/bart-large-cnn": "Facebook BART (High Quality)",
        "t5-small": "T5 Small (Fast)",
        "t5-base": "T5 Base (Balanced)"
    }

    selected_model = st.selectbox("Choose AI Model", list(model_options.keys()),
                                  format_func=lambda x: model_options[x])

    # URL input
    url = st.text_input("Enter article URL:", placeholder="https://example.com/article")

    if st.button("🚀 Summarize Article"):
        if not url:
            st.error("Please enter a URL")
            return

        with st.spinner("Extracting article content..."):
            article_text = extract_article_content(url)

        if not article_text:
            return

        st.success(f"Extracted {len(article_text)} characters")

        with st.spinner("Generating AI summary..."):
            summary = summarize_text(article_text, selected_model)

        if summary:
            st.markdown("### 🤖 AI Summary")
            st.write(summary)

            # GPU status
            gpu_status = "GPU accelerated" if torch.cuda.is_available() else "CPU processing"
            st.info(f"Processing: {gpu_status}")

if __name__ == "__main__":
    main()