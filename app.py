import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# --- NLTK Setup ---
# Download stopwords (required for the cleaning function)
try:
    # Check if 'stopwords' is already available
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    # If not found, download it
    nltk.download('stopwords')

# Define global objects based on the user's training script
STOPWORDS = set(stopwords.words('english'))
stemmer = PorterStemmer()

# --- MOCK TRAINING & MODEL SETUP ---
# CRITICAL: Since external .pkl files cannot be loaded, we must create a 
# self-contained model by training a placeholder vectorizer and classifier 
# on a small, representative dataset. This demonstrates the pipeline.

@st.cache_resource
def setup_mock_model():
    """Trains a mock CountVectorizer and Logistic Regression Model."""
    # 1. Mock Data (Representative Alexa reviews and feedback) - Significantly expanded and diversified
    mock_reviews = [
        # 25 Positive Reviews (1)
        "I love my new Alexa. Great sound and very useful.",
        "The black color looks great on my counter.",
        "Works exactly as advertised. Five stars!",
        "My whole family uses it for music and news.",
        "Setup was simple and flawless.",
        "I think this product is fantastic for the price.",
        "Super easy to set up and the sound clarity is amazing.",
        "Great addition to my kitchen. Very happy with the purchase.",
        "The device is wonderful and reliable, a true help.",
        "Exceptional value and brilliant performance.",
        "This is the best smart speaker I have ever owned. Excellent!",
        "The volume is loud and the quality is crisp and clear.",
        "Perfect for home automation and setting up routines.",
        "Highly satisfied with the purchase and the features.",
        "Would recommend to anyone looking for a smart assistant.",
        "A game changer! So happy I finally bought this device.",
        "Excellent product and fast shipping. Zero issues.",
        "The voice commands are always spot on and accurate.",
        "Very intuitive and integrates smoothly with my phone.",
        "The design is sleek and modern, looks beautiful.",
        "Absolutely fabulous for playing streaming music.",
        "Couldn't be happier with this product's capability.",
        "Reliable connection and fantastic microphone range.",
        "It's a definite upgrade from my old speaker.",
        "Five out of five stars, amazing value!",
        
        # 25 Negative Reviews (0) - REINFORCED: Stronger and more explicit negative vocabulary
        "It stopped working after a week. Very frustrating and disappointing.",
        "I hate the echo feature. It doesn't listen to me.",
        "It's okay, but the voice recognition needs improvement.",
        "Terrible product. Wasted my money.",
        "Wish the battery lasted longer and it had **bad** volume.", 
        "I had to return it immediately because it failed to connect.",
        "Customer service was unhelpful when I called about my issue.",
        "Completely **broken** after one month, absolutely unacceptable.",
        "The response time is sluggish and often freezes.",
        "This is totally **useless** and a complete waste of time and money.", 
        "It's a faulty device, constantly giving me errors.",
        "I am very disappointed with the **poor** sound quality.", 
        "The performance of this device is **bad** and simply doesn't meet expectations.", 
        "The setup was unnecessarily complicated and frustrating.",
        "It stopped responding to voice commands after the update.",
        "Worst tech purchase I've made all year. Highly regret it.",
        "The microphone is **terrible** and never hears me correctly.",
        "The app integration is messy and full of **bugs**.",
        "The quality is very **poor** and it feels cheap, **terrible** value.", 
        "It is **unreliable** and drops the WiFi connection constantly.",
        "The plastic shell feels cheap and prone to breaking.",
        "I am forced to repeat myself multiple times.",
        "Avoid this device, it has been nothing but trouble.",
        "A major failure and **bad** purchase for smart home.", 
        "The speaker distorts sound at high volumes, **useless** for music.", 
    ]
    # 25 Positive (1) and 25 Negative (0)
    mock_feedback = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    # 2. Text Preprocessing (Exactly as in the user's script)
    mock_corpus = []
    for review in mock_reviews:
        review_clean = re.sub('[^a-zA-Z]',' ', review)
        review_clean = review_clean.lower().split()
        review_clean = [stemmer.stem(word) for word in review_clean if not word in STOPWORDS]
        review_clean = ' '.join(review_clean)
        mock_corpus.append(review_clean)

    # 3. Vectorization (Mock CountVectorizer, max_features used in original script)
    mock_cv = CountVectorizer(max_features=2500)
    X_mock = mock_cv.fit_transform(mock_corpus)
    
    # 4. Mock Model Training (Logistic Regression)
    mock_model = LogisticRegression(random_state=42)
    mock_model.fit(X_mock, mock_feedback)
    
    return mock_cv, mock_model

# Load the mock model and vectorizer
CV, MODEL = setup_mock_model()


# --- PREPROCESSING FUNCTION ---
def clean_and_stem(review):
    """Applies the same cleaning and stemming logic used in the training script."""
    # 1. Remove non-alphabetical characters
    review = re.sub('[^a-zA-Z]',' ', review)
    # 2. Lowercase and split
    review = review.lower().split()
    # 3. Stemming and stopword removal
    review = [stemmer.stem(word) for word in review if word not in STOPWORDS]
    # 4. Join back into a single string
    review = ' '.join(review)
    return review

# --- STREAMLIT UI & LOGIC ---

def main():
    st.set_page_config(page_title="Alexa Review Sentiment Analyzer", layout="centered")

    st.title("🗣️ Alexa Review Sentiment Analyzer")
    st.markdown("""
    This application simulates a machine learning model trained on Amazon Alexa customer reviews.
    Enter a review below to predict if the sentiment is **Positive (1)** or **Negative (0)**.
    """)

    # --- Input Area ---
    review_input = st.text_area(
        "Enter an Amazon Alexa Product Review:",
        placeholder="e.g., 'I love the new features and the sound is amazing.'",
        height=150
    )

    # --- Prediction Logic ---
    if st.button("Analyze Sentiment", type="primary", use_container_width=True):
        if review_input:
            with st.spinner('Analyzing review...'):
                
                # 1. Preprocess the input text
                processed_review = clean_and_stem(review_input)
                
                # 2. Vectorize the processed text using the trained CountVectorizer
                review_vector = CV.transform([processed_review])
                
                # 3. Predict the sentiment and probability
                prediction = MODEL.predict(review_vector)
                probabilities = MODEL.predict_proba(review_vector)[0]
                
                negative_prob = probabilities[0]
                positive_prob = probabilities[1]
                
                # 4. Display Result with parallel graph
                st.subheader("Analysis Result")
                
                # Define columns for the side-by-side display
                col_main_result, col_graph = st.columns([1, 1]) # 50/50 split
                
                # --- Left Column: Main Result ---
                with col_main_result:
                    if prediction[0] == 1:
                        st.success(f"✅ POSITIVE Feedback (1)")
                        st.markdown(f"**Confidence:** **{positive_prob:.2%}**")
                        st.balloons()
                    else:
                        st.error(f"❌ NEGATIVE Feedback (0)")
                        st.markdown(f"**Confidence:** **{negative_prob:.2%}**")
                        
                # --- Right Column: Visualization (Graph) ---
                with col_graph:
                    st.markdown("##### Sentiment Gauge")
                    st.markdown(
                        f"""
                        <div style='display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: -10px;'>
                            <span>Negative {negative_prob:.1%}</span>
                            <span>Positive {positive_prob:.1%}</span>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    # The progress bar acts as the simple graph/gauge
                    st.progress(positive_prob)
                    
                st.divider() # Use a divider for clean separation
                
                # --- Confidence Breakdown (Optional, below the main results) ---
                st.write("###### Detailed Confidence Metrics")
                
                col_neg_metric, col_pos_metric = st.columns(2)
                
                with col_neg_metric:
                    st.metric(
                        label="Negative (0)",
                        value=f"{negative_prob:.2%}",
                    )
                    
                with col_pos_metric:
                    st.metric(
                        label="Positive (1)",
                        value=f"{positive_prob:.2%}",
                    )
                
                st.markdown("---")
                st.caption(f"Processed Text (Stems): `{processed_review}`")
                
        else:
            st.warning("Please enter a review before analyzing the sentiment.")

if __name__ == "__main__":
    main()