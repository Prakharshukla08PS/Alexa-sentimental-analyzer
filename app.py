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
try:
    # Check if 'stopwords' is already available
    nltk.data.find('corpora/stopwords')
except LookupError: 
    # If not found, download it
    nltk.download('stopwords')

# Define global objects
STOPWORDS = set(stopwords.words('english'))
stemmer = PorterStemmer()

# --- MOCK TRAINING & MODEL SETUP (EXPANDED DATA) ---
# CRITICAL: Since external .pkl files cannot be loaded, we must create a 
# self-contained model by training a placeholder vectorizer and classifier 
# on a small, representative dataset. This is now expanded to 200 reviews.

@st.cache_resource
def setup_mock_model():
    """Trains a mock CountVectorizer and Logistic Regression Model with 200 data points."""
    
    # 1. EXPANDED MOCK DATA (100 Positive & 100 Negative Reviews)
    # The expansion focuses on a wider variety of vocabulary and topics.
    
    # 100 Positive Reviews (1)
    mock_positive_reviews = [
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
        "The Echo Dot is perfect for my bedroom, compact and powerful.",
        "Fantastic for controlling my lights and thermostat with a simple command.",
        "Setup was a breeze, connected to my smart home devices instantly.",
        "The improved speaker quality is noticeable, I use it for podcasts daily.",
        "Love the feature of calling family members for free.",
        "Best purchase this year, makes my morning routine so much easier.",
        "It understands my accent perfectly, never misses a beat.",
        "The charcoal fabric design is stylish and fits my decor.",
        "Incredible for setting reminders and calendar events.",
        "Great companion for a busy person, truly smart!",
        "The speaker is loud enough for a party, very impressed.",
        "I bought one for my parents, they love how easy it is to use.",
        "It’s surprisingly accurate with complex questions.",
        "Highly recommend the new generation, big step up.",
        "The price is great for the technology you get, outstanding.",
        "A truly seamless and enjoyable experience.",
        "I use it all the time for controlling my TV, super convenient.",
        "Fantastic bass and rich sound for such a small device.",
        "The app integration is solid and easy to manage.",
        "Zero regrets, it simplifies my life significantly.",
        "Very pleased with the speed of its response.",
        "I was skeptical but now I'm completely sold, brilliant device.",
        "The ability to set multi-step routines is a life saver.",
        "It makes a wonderful gift, everyone should have one.",
        "Perfect size and the sound quality is top-notch.",
        "Best in class for its size and cost, a must-buy.",
        "So much fun to play games and trivia with Alexa.",
        "The new features are truly innovative and useful.",
        "Works well with all my third-party smart gadgets.",
        "The display is bright and clear, excellent for quick info.",
        "A delightful and responsive device, I use it daily.",
        "The best smart hub I have tried so far, highly stable.",
        "Unbelievable clarity when playing classical music.",
        "My children interact with it for homework help.",
        "Simple to operate, even for a non-tech savvy person.",
        "Completely satisfied, the utility is endless.",
        "Great battery life when unplugged, surprisingly portable.",
        "The microphone is sensitive and picks up whispers.",
        "An elegant and essential piece of smart home technology.",
        "The setup guide was the clearest I've ever seen.",
        "Thrilled with the performance, surpasses all expectations.",
        "It has a lovely, warm sound profile, great for background music.",
        "Reliable internet connection, never drops a command.",
        "Excellent purchase, it was delivered quickly and works great.",
        "The speaker grille looks premium and feels durable.",
        "Absolutely love the new clock display feature.",
        "It’s a great motivator for my fitness routines.",
        "Flawless integration with my home security system.",
        "I'm impressed by how many skills Alexa has learned.",
        "Worth every penny, a fantastic piece of tech.",
        "Very fast processing time for all my requests.",
        "Great value bundle, I got a fire stick with it too.",
        "The voice recognition is stunningly good.",
        "I use it for cooking timers all the time, perfect.",
        "It’s sturdy and well-built, feels like a quality product.",
        "A genuinely smart assistant, I rely on it heavily now.",
        "My favorite gadget, it makes the house feel futuristic.",
        "The music streaming options are diverse and easy to access.",
        "It’s a thoughtful and well-executed device.",
        "The latest update improved its functionality immensely.",
        "Extremely helpful for scheduling my hectic day.",
        "I am continually discovering new, useful features.",
        "Definitely recommend getting the premium sound version.",
        "Super versatile and easy to move between rooms.",
        "The best gift I received all year, truly appreciated.",
        "It plays white noise perfectly for sleeping.",
        "A powerful little speaker, much better than expected.",
        "So happy with the color and the material quality.",
        "The Echo Show screen is perfect for video calls.",
        "I love the daily briefings and personalized news.",
        "It's made my life much more convenient, thank you!",
        "Brilliant piece of engineering, highly effective.",
        "Couldn't ask for a better smart home centerpiece.",
    ]
    
    # 100 Negative Reviews (0) - Reinforced with stronger negative vocabulary
    mock_negative_reviews = [
        "It stopped working after a week. Very frustrating and disappointing.",
        "I hate the echo feature. It doesn't listen to me.",
        "It's okay, but the voice recognition needs improvement.",
        "Terrible product. Wasted my money.",
        "Wish the battery lasted longer and it had bad volume.", 
        "I had to return it immediately because it failed to connect.",
        "Customer service was unhelpful when I called about my issue.",
        "Completely broken after one month, absolutely unacceptable.",
        "The response time is sluggish and often freezes.",
        "This is totally useless and a complete waste of time and money.", 
        "It's a faulty device, constantly giving me errors.",
        "I am very disappointed with the poor sound quality.", 
        "The performance of this device is bad and simply doesn't meet expectations.", 
        "The setup was unnecessarily complicated and frustrating.",
        "It stopped responding to voice commands after the update.",
        "Worst tech purchase I've made all year. Highly regret it.",
        "The microphone is terrible and never hears me correctly.",
        "The app integration is messy and full of bugs.",
        "The quality is very poor and it feels cheap, terrible value.", 
        "It is unreliable and drops the WiFi connection constantly.",
        "The plastic shell feels cheap and prone to breaking.",
        "I am forced to repeat myself multiple times.",
        "Avoid this device, it has been nothing but trouble.",
        "A major failure and bad purchase for smart home.", 
        "The speaker distorts sound at high volumes, useless for music.", 
        "The wake word is hit-or-miss, mostly a miss.",
        "I keep getting phantom activations which is annoying.",
        "Sound is tinny and lacks any decent bass response.",
        "It cannot handle two commands at once, very inflexible.",
        "I find the constant listening a serious invasion of privacy.",
        "Too many features are locked behind an extra subscription.",
        "The speaker is much smaller than I anticipated, low quality.",
        "I had trouble linking it to my Spotify account, very difficult.",
        "Glitches constantly, I have to unplug and replug it daily.",
        "This device is a glorified paperweight, does nothing right.",
        "I would not recommend this to my worst enemy, awful.",
        "It's always telling me it 'doesn't know that', frustrating.",
        "The screen version is too reflective and hard to see.",
        "My old basic speaker was better than this expensive junk.",
        "It loses connection to my smart plugs all the time.",
        "The power cable is too short, poor design choice.",
        "I tried to return it but the process was a nightmare.",
        "The volume control is erratic and inconsistent.",
        "Don't waste your money, this product is flawed.",
        "I wish I had bought the competitor's device instead.",
        "The clock display is too dim at night, cannot read it.",
        "My children can't get it to understand them, useless.",
        "It frequently misidentifies songs, very irritating.",
        "The constant updates are disruptive and unhelpful.",
        "The price is too high for such a mediocre performance.",
        "A huge letdown, I expected so much more from Amazon.",
        "The base rattles when music is played at medium volume.",
        "It never correctly sets a cooking timer when my kitchen is noisy.",
        "The device feels very buggy, like unfinished software.",
        "I spent hours troubleshooting the connectivity.",
        "It's overly complex for basic functions, poorly designed.",
        "The microphone array seems defective, low sensitivity.",
        "I had a much better experience with the previous model.",
        "The included documentation was confusing and unhelpful.",
        "I’m constantly losing my Wi-Fi signal with this thing.",
        "This is my second unit and it has the same problems.",
        "The voice response sounds robotic and unnatural.",
        "It's slow to boot up after being unplugged, takes forever.",
        "I would give this zero stars if possible, truly awful.",
        "It often confuses names and sets the wrong reminders.",
        "The video quality on the screen is grainy and poor.",
        "I'm tired of shouting commands at it to be heard.",
        "A complete downgrade from the last generation.",
        "The materials feel cheap and not durable at all.",
        "It constantly interrupts my music with irrelevant suggestions.",
        "It is slow and unresponsive most of the time, terrible lag.",
        "The speaker produces a buzzing noise at low volume.",
        "I regret this impulsively bought device, major mistake.",
        "The smart home control is unreliable and frustrating to use.",
        "It fails to connect to my calendar more often than it works.",
        "The default settings are intrusive and hard to change.",
        "I am going back to my old system, this is too much trouble.",
        "The microphones pick up too much background noise.",
        "I do not like the appearance or the bulky size.",
        "A disappointing purchase, nowhere near worth the cost.",
        "It resets itself randomly, causing all my routines to fail.",
        "The setup app kept crashing on my Android phone.",
        "My data and privacy feel compromised by this device.",
        "It’s an expensive gadget that provides little utility.",
        "The sound profile is flat and muddy, not for audiophiles.",
        "I find the lack of a proper reset button very annoying.",
        "The touch screen is not sensitive and often unresponsive.",
        "This is the last Amazon product I will ever buy.",
        "I cannot get the custom wake word feature to work.",
        "It's a noisy and distracting presence in my living room.",
        "I am very unhappy with the device and its limitations.",
        "It has a serious flaw in its power management system.",
        "The connection range to other devices is pitifully short.",
        "It constantly disconnects from my phone's Bluetooth.",
        "The color I received was wrong, and the return was a hassle.",
        "It’s a useless toy for simple commands and nothing more.",
        "I cannot rely on it for important information or timers.",
        "This is an absolute fail for smart home enthusiasts.",
    ]

    mock_reviews = mock_positive_reviews + mock_negative_reviews
    # 100 Positive (1) and 100 Negative (0)
    mock_feedback = [1] * len(mock_positive_reviews) + [0] * len(mock_negative_reviews)

    # 2. Text Preprocessing (Exactly as in the user's script)
    mock_corpus = []
    for review in mock_reviews:
        review_clean = re.sub('[^a-zA-Z]',' ', review)
        review_clean = review_clean.lower().split()
        review_clean = [stemmer.stem(word) for word in review_clean if word not in STOPWORDS]
        review_clean = ' '.join(review_clean)
        mock_corpus.append(review_clean)

    # 3. Vectorization (Mock CountVectorizer, max_features used in original script)
    # The max_features parameter is kept the same to simulate an existing model's vocabulary limit.
    mock_cv = CountVectorizer(max_features=2500)
    X_mock = mock_cv.fit_transform(mock_corpus)
    
    # 4. Mock Model Training (Logistic Regression)
    mock_model = LogisticRegression(random_state=42)
    mock_model.fit(X_mock, mock_feedback)
    
    # Report the expanded dataset size in the console/logs
    print(f"Mock model trained on {len(mock_reviews)} total samples ({len(mock_positive_reviews)} positive, {len(mock_negative_reviews)} negative).")
    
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
    st.markdown(f"""
    This application simulates a machine learning model trained on Amazon Alexa customer reviews.
    The current mock model is trained on an **expanded dataset of 200 reviews** (100 positive, 100 negative).
    Enter a review below to predict if the sentiment is **Positive (1)** or **Negative (0)**.
    """)

    # --- Input Area ---
    review_input = st.text_area(
        "Enter an Amazon Alexa Product Review:",
        placeholder="e.g., 'I love the new features and the sound is amazing.' or 'The device is broken and the quality is terrible.'",
        height=150
    )

    # --- Prediction Logic ---
    if st.button("Analyze Sentiment", type="primary", use_container_width=True):
        if review_input:
            with st.spinner('Analyzing review...'):
                
                # 1. Preprocess the input text
                processed_review = clean_and_stem(review_input)

                # Guard against empty processed text (e.g., review only contains stop words)
                if not processed_review:
                    st.warning("The review contained only common words (stopwords) or non-alphabetical characters. Please enter a more substantial review.")
                    return
                
                # 2. Vectorize the processed text using the trained CountVectorizer
                # Note: CountVectorizer expects an iterable of strings, so we pass [processed_review]
                review_vector = CV.transform([processed_review])
                
                # 3. Predict the sentiment and probability
                prediction = MODEL.predict(review_vector)
                probabilities = MODEL.predict_proba(review_vector)[0]
                
                # Extract probabilities for clarity
                negative_prob = probabilities[0]
                positive_prob = probabilities[1]
                
                # 4. Display Result with parallel graph
                st.subheader("Analysis Result")
                
                # Define columns for the side-by-side display
                col_main_result, col_graph = st.columns([1, 1]) # 50/50 split
                
                # --- Left Column: Main Result ---
                with col_main_result:
                    if prediction[0] == 1:
                        st.success(f"✅ **POSITIVE Feedback (1)**")
                        st.markdown(f"**Confidence:** **{positive_prob:.2%}**")
                        st.balloons()
                    else:
                        st.error(f"❌ **NEGATIVE Feedback (0)**")
                        st.markdown(f"**Confidence:** **{negative_prob:.2%}**")
                        
                # --- Right Column: Visualization (Graph) ---
                with col_graph:
                    st.markdown("##### Sentiment Gauge")
                    
                    # Using columns for better alignment of the labels
                    neg_col, pos_col = st.columns(2)
                    with neg_col:
                        st.markdown(f"<div style='text-align: left; font-size: 0.8rem;'>Negative {negative_prob:.1%}</div>", unsafe_allow_html=True)
                    with pos_col:
                        st.markdown(f"<div style='text-align: right; font-size: 0.8rem;'>Positive {positive_prob:.1%}</div>", unsafe_allow_html=True)
                        
                    # The progress bar acts as the simple graph/gauge
                    st.progress(positive_prob)
                    
                st.divider() # Use a divider for clean separation
                
                # --- Confidence Breakdown (Optional, below the main results) ---
                st.write("###### Detailed Confidence Metrics")
                
                col_neg_metric, col_pos_metric = st.columns(2)
                
                with col_neg_metric:
                    st.metric(
                        label="Negative (0) Probability",
                        value=f"{negative_prob:.2%}",
                    )
                    
                with col_pos_metric:
                    st.metric(
                        label="Positive (1) Probability",
                        value=f"{positive_prob:.2%}",
                    )
                
                st.markdown("---")
                st.caption(f"Processed Text (Stems): `{processed_review}`")
                
        else:
            st.warning("Please enter a review before analyzing the sentiment.")

if __name__ == "__main__":
    main()