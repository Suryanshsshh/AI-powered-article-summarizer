# AI Article Summarizer

An intelligent web application that automatically summarizes articles from URLs using advanced AI models.

## Features

- **URL-based Summarization**: Input any article URL and get an AI-generated summary
- **Multiple AI Models**: Choose from Facebook BART, T5-small, or T5-base models
- **Customizable Length**: Adjust minimum and maximum summary lengths
- **GPU Acceleration**: Automatic GPU detection for faster processing
- **Web Scraping**: Intelligent extraction of article content from web pages
- **Real-time Processing**: Instant summarization with progress indicators

## Architecture

### System Components

1. **Frontend (Streamlit)**: Web interface for user interaction
2. **Web Scraping Layer**: BeautifulSoup for HTML parsing and content extraction
3. **AI Model Layer**: Hugging Face Transformers for summarization
4. **GPU Acceleration Layer**: PyTorch for hardware acceleration

### Data Flow

```
User Input (URL) → Web Scraping → Content Extraction → AI Summarization → Output Display
```

### Technologies Used

- **Python**: Core programming language
- **Streamlit**: Web application framework
- **Transformers**: AI model library
- **BeautifulSoup**: HTML parsing
- **Requests**: HTTP client
- **PyTorch**: Deep learning framework

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Usage

1. Open the application in your browser
2. Enter the URL of an article you want to summarize
3. Select your preferred AI model and summary length
4. Click "Summarize Article" to generate the summary

## How to Run the Project
- streamlit run enhanced_app.py

## Model Information

- **Facebook BART Large CNN**: High-quality summarization, good for news articles
- **T5 Small**: Fast processing, good balance of speed and quality
- **T5 Base**: Better quality than T5-small, slightly slower

## Deployment

This application can be deployed as:
- Local web application
- Docker container
- Cloud platform (Heroku, AWS, etc.)

## Future Enhancements

- Support for multiple languages
- Batch processing of multiple URLs
- Integration with news APIs
- Custom model training
- Export summaries to PDF/Word
