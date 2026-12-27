# Sentiment and Text Insights App

This is one of my GenAI projects built with Python, Hugging Face Transformers, Groq LLM and Streamlit.

The idea is simple - take customer reviews and automatically find the sentiment, important names/places, and a short summary.

**Live Demo:** Add your Streamlit link here after deployment

## What this app does

- **Sentiment Analysis** - It tells if a review is Positive, Negative or Neutral with confidence score. I used DistilBERT multilingual model for this. The model gives 5 labels like Very Positive and Very Negative, I combined them into 3 classes.
- **NER** - It extracts entities like Person, Organization, Location from the review. Used BERT Base model (`dslim/bert-base-NER`).
- **Summarization** - It gives a short 2-line summary of long reviews. I used Groq LLM API for this for fast cloud deployment.

## Features

- You can type a single review and get results instantly
- You can also upload a CSV file with many reviews, it will analyze all of them and give you a new CSV to download
- Added bar chart for sentiment distribution
- Confidence score for sentiment and entities

## Tech Stack

- Python
- Streamlit
- Hugging Face Transformers
- DistilBERT Multilingual
- BERT Base
- Groq LLM
- Pandas

## How to run this project

1. Clone the repo
2. Install requirements: `pip install -r requirements.txt`
3. Add your Groq API key in `.streamlit/secrets.toml`:
   `GROQ_API_KEY = "your_api_key"`
4. Run the app: `streamlit run app.py`

## Note

This project uses pretrained models for inference. It does not train models from scratch.

Developed by Diddakuntla Nithin Reddy
