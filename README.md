# Sentiment and Text Insights App

This is one of my GenAI projects built with Python, Hugging Face Transformers and Streamlit. 

The idea is simple - take customer reviews and automatically find the sentiment, important names/places, and a short summary.

### What this app does

- **Sentiment Analysis** - It tells if a review is Positive, Negative or Neutral with confidence score. I used DistilBERT multilingual model for this.
- **NER** - It extracts entities like Person, Organization, Location from the review. Used BERT Large model.
- **Summarization** - It gives a short 2-line summary of long reviews. I used Qwen2 0.5B Instruct model here. Earlier I was using summarization pipeline but in Transformers V5 it was removed, so I changed it to text-generation with chat template.

### Features

- You can type a single review and get results instantly
- You can also upload a CSV file with many reviews, it will analyze all of them and give you a new CSV to download
- Added bar chart for sentiment distribution

### How to run this project

1. Clone the repo
2. Install requirements
