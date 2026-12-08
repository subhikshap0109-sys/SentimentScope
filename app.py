
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬"
)

st.title("🎬 Movie Review Sentiment Analyzer")

st.write("Enter your movie review and discover its sentiment!")

review = st.text_area("Write your movie review here:")

if st.button("Analyze Sentiment"):

    if review.strip():

        review_tfidf = vectorizer.transform([review])

        prediction = model.predict(review_tfidf)[0]

        probabilities = model.predict_proba(review_tfidf)[0]

        emojis = {
            "Positive": "😍",
            "Negative": "😡",
            "Moderate": "😐"
        }

        confidence = max(probabilities) * 100

        st.subheader(
            f"{emojis[prediction]} {prediction} Review"
        )

        st.write(f"Model Confidence: {confidence:.2f}%")

    else:
        st.warning("Please enter a movie review!")
