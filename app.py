
import streamlit as st
import pandas as pd
import torch

from transformers import pipeline


# ==========================================
# 1. STREAMLIT CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Sentiment and Text Insights App",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Sentiment and Text Insights App")

# st.caption(
#     "Python | Hugging Face Transformers | Streamlit "
#     "| By Diddakuntla Nithin Reddy"
# )

# st.divider()


# ==========================================
# 2. LOAD PRETRAINED MODELS
# ==========================================

@st.cache_resource(show_spinner="Loading AI models... Please wait.")

def load_models():

    device = 0 if torch.cuda.is_available() else -1

    # Sentiment Analysis Model
    sentiment = pipeline(
        "sentiment-analysis",
        model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        device=device
    )

    # Named Entity Recognition Model
    ner = pipeline(
        "ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",
        device=device
    )

    # Text Generation Model
    summarizer = pipeline(
        "text-generation",
        model="Qwen/Qwen2-0.5B-Instruct",
        device=device
    )

    return sentiment, ner, summarizer


# ==========================================
# 3. SENTIMENT ANALYSIS
# ==========================================

def analyze_sentiment(text, sentiment_analyzer):

    results = sentiment_analyzer(
        text,
        top_k=None,
        truncation=True
    )

    if results and isinstance(results[0], list):
        results = results[0]

    scores = {
        "Positive": 0.0,
        "Neutral": 0.0,
        "Negative": 0.0
    }

    for result in results:

        label = result["label"].lower()
        score = float(result["score"])

        if "very positive" in label or label == "positive":

            scores["Positive"] += score

        elif "very negative" in label or label == "negative":

            scores["Negative"] += score

        elif "neutral" in label:

            scores["Neutral"] += score

    if sum(scores.values()) == 0:

        raise ValueError(
            "Unexpected sentiment labels returned by the model."
        )

    predicted = max(scores, key=scores.get)

    confidence = scores[predicted]

    return predicted, confidence, scores


# ==========================================
# 4. NAMED ENTITY RECOGNITION
# ==========================================

def analyze_ner(text, ner_analyzer):

    # Limit input length to reduce the risk of
    # exceeding BERT's maximum token length.

    text = text[:1200]

    # IMPORTANT:
    # Do not pass truncation=True directly here.
    # Your current NER pipeline version does not
    # accept truncation as a pipeline argument.

    entities = ner_analyzer(text)

    extracted = []

    for entity in entities:

        extracted.append({

            "Entity": entity["word"],

            "Category": entity["entity_group"],

            "Confidence": round(
                float(entity["score"]) * 100, 2
            )

        })

    return extracted


# ==========================================
# 5. TEXT SUMMARIZATION USING QWEN
# ==========================================

def analyze_summary(text, summarizer):

    if len(text.split()) < 25:

        return "Text is too short for separate summarization."

    tokenizer = summarizer.tokenizer

    messages = [

        {
            "role": "system",

            "content": (
                "You are a professional text summarization assistant. "
                "Summarize only the information provided. "
                "Do not invent facts."
            )
        },

        {
            "role": "user",

            "content": (
                "Summarize the following text in two short sentences:\n\n"
                + text
            )
        }

    ]

    # Apply Qwen chat template

    prompt = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True

    )

    result = summarizer(

        prompt,

        max_new_tokens=64,

        do_sample=False,

        return_full_text=False,

        truncation=True,

        pad_token_id=tokenizer.eos_token_id

    )

    summary = result[0]["generated_text"].strip()

    return summary if summary else "No summary generated."


# ==========================================
# 6. COMPLETE TEXT ANALYSIS
# ==========================================

def analyze_text(text, models):

    sentiment_model, ner_model, summary_model = models

    # Sentiment
    sentiment, confidence, scores = analyze_sentiment(
        text,
        sentiment_model
    )

    # Named Entity Recognition
    entities = analyze_ner(
        text,
        ner_model
    )

    # Summarization
    summary = analyze_summary(
        text,
        summary_model
    )

    return {

        "sentiment": sentiment,

        "confidence": confidence,

        "scores": scores,

        "entities": entities,

        "summary": summary

    }


# ==========================================
# 7. LOAD MODELS
# ==========================================

try:

    sentiment_analyzer, ner_analyzer, summarizer = load_models()

    models = (

        sentiment_analyzer,

        ner_analyzer,

        summarizer

    )

    st.sidebar.success("All models loaded successfully!")

    st.sidebar.markdown(
        """
        ### Project Information

        **Sentiment:** DistilBERT

        **NER:** BERT Large

        **Summarization:** Qwen2 0.5B

        ---

        **Developed by:**

        Diddakuntla Nithin Reddy
        """
    )

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.stop()


# ==========================================
# 8. APPLICATION TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([

    "📝 Single Review",

    "📁 CSV Upload",

    "📊 Dashboard"

])


# ==========================================
# 9. SINGLE REVIEW ANALYSIS
# ==========================================

with tab1:

    st.subheader("Customer Review Analysis")

    text = st.text_area(

        "Enter Customer Review:",

        height=160,

        placeholder="Enter your customer review here..."

    )

    if st.button("Analyze Text", type="primary"):

        if not text.strip():

            st.warning("Please enter some text.")

        else:

            try:

                with st.spinner("Analyzing your review..."):

                    result = analyze_text(text, models)

                # --------------------------
                # SENTIMENT ANALYSIS
                # --------------------------

                st.subheader("1. Sentiment Analysis")

                col1, col2 = st.columns(2)

                col1.metric(

                    "Predicted Sentiment",

                    result["sentiment"]

                )

                col2.metric(

                    "Confidence Score",

                    f'{result["confidence"] * 100:.2f}%'

                )

                st.write("Sentiment Class Scores")

                sentiment_df = pd.DataFrame(

                    result["scores"].items(),

                    columns=["Sentiment", "Score"]

                )

                st.bar_chart(

                    sentiment_df.set_index("Sentiment")

                )

                # --------------------------
                # NER
                # --------------------------

                st.subheader("2. Named Entity Recognition")

                if result["entities"]:

                    st.dataframe(

                        pd.DataFrame(result["entities"]),

                        use_container_width=True,

                        hide_index=True

                    )

                else:

                    st.info("No entities found.")

                # --------------------------
                # SUMMARIZATION
                # --------------------------

                st.subheader("3. Text Summarization")

                st.success(result["summary"])

            except Exception as error:

                st.error(f"Analysis error: {error}")


# ==========================================
# 10. CSV BATCH ANALYSIS
# ==========================================

with tab2:

    st.subheader("Upload Customer Reviews")

    uploaded_file = st.file_uploader(

        "Upload CSV File",

        type=["csv"]

    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.warning("CSV file is empty.")

            else:

                st.write("Dataset Preview")

                st.dataframe(

                    df.head(),

                    use_container_width=True

                )

                # Find text columns

                text_columns = df.select_dtypes(

                    include=["object", "string"]

                ).columns.tolist()

                if not text_columns:

                    st.error("No text columns found.")

                else:

                    selected_col = st.selectbox(

                        "Select Review Column:",

                        text_columns

                    )

                    max_rows = st.number_input(

                        "Maximum rows (0 = all rows)",

                        min_value=0,

                        max_value=len(df),

                        value=min(100, len(df))

                    )

                    if st.button(

                        "Analyze CSV",

                        type="primary"

                    ):

                        data = (

                            df if max_rows == 0

                            else df.head(int(max_rows))

                        )

                        sentiments = []

                        scores = []

                        entities_list = []

                        summaries = []

                        progress = st.progress(0)

                        status = st.empty()

                        total = len(data)

                        # Process each review

                        for i, review in enumerate(

                            data[selected_col],

                            start=1

                        ):

                            if pd.isna(review) or not str(review).strip():

                                sentiments.append("Empty")

                                scores.append(None)

                                entities_list.append("None")

                                summaries.append("")

                            else:

                                try:

                                    review = str(review)

                                    result = analyze_text(

                                        review[:4000],

                                        models

                                    )

                                    sentiments.append(

                                        result["sentiment"]

                                    )

                                    scores.append(

                                        round(

                                            result["confidence"] * 100,

                                            2

                                        )

                                    )

                                    entities_list.append(

                                        ", ".join(

                                            e["Entity"] + "(" + e["Category"] + ")"

                                            for e in result["entities"]

                                        )

                                    )

                                    summaries.append(

                                        result["summary"]

                                    )

                                except Exception as error:

                                    sentiments.append("ERROR")

                                    scores.append(None)

                                    entities_list.append("None")

                                    summaries.append(str(error))

                            progress.progress(i / total)

                            status.write(

                                f"Processed {i} of {total} reviews"

                            )

                        # Create output DataFrame

                        output = data.copy()

                        output["Sentiment"] = sentiments

                        output["Confidence %"] = scores

                        output["Entities"] = entities_list

                        output["Summary"] = summaries

                        st.success(

                            "CSV analysis completed successfully!"

                        )

                        st.dataframe(

                            output,

                            use_container_width=True

                        )

                        # Download results

                        csv_data = output.to_csv(

                            index=False

                        ).encode("utf-8-sig")

                        st.download_button(

                            "📥 Download Results CSV",

                            data=csv_data,

                            file_name="analyzed_reviews.csv",

                            mime="text/csv"

                        )

                        # Sentiment distribution

                        st.subheader("Sentiment Distribution")

                        st.bar_chart(

                            output["Sentiment"].value_counts()

                        )

        except Exception as error:

            st.error(f"CSV processing error: {error}")


# ==========================================
# 11. DASHBOARD
# ==========================================

with tab3:

    st.subheader("About This Project")

    st.markdown("""

    ### Project Objective

    This application automatically analyzes customer
    reviews using pretrained Transformer models.

    ### 1. Sentiment Analysis

    - Positive
    - Neutral
    - Negative

    ### 2. Named Entity Recognition

    - Person
    - Organization
    - Location
    - Miscellaneous

    ### 3. Text Summarization

    - Generates concise summaries.
    - Uses Qwen2 instruction-based generation.

    ### Technologies Used

    - Python
    - Hugging Face Transformers
    - DistilBERT
    - BERT Large
    - Qwen2 0.5B
    - Pandas
    - Streamlit

    ### Input Methods

    - Single customer review
    - CSV batch upload

    ### Output

    - Sentiment predictions
    - Confidence scores
    - Extracted entities
    - Text summaries
    - Downloadable CSV results

    """)

    st.info(
        "This project uses pretrained models for inference. "
        "It does not train models from scratch."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(

    # "Sentiment and Text Insights App | "

    # "Developed by Diddakuntla Nithin Reddy"

)
