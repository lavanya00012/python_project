import streamlit as st
import joblib

# Custom CSS
st.markdown("""
<style>
body {
    background-color: #000000;
    color: #90ee90;
}
textarea, .stButton>button {
    background-color: #111;
    color: #90ee90;
    border: 1px solid #444;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("model.pkl")

# UI
st.markdown("<h1 style='color:lightgreen;'>📰 Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("---")
news = st.text_area("📝 Enter News Text Here", height=200)

if st.button("Check"):
    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:
        pred = model.predict([news])[0]
        if pred == 1:
            st.success("✅ This is REAL news.")
        else:
            st.error("🚨 This is FAKE news.")
