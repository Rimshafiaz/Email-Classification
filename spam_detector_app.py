import streamlit as st
import joblib
from sklearn.pipeline import Pipeline


pipeline = joblib.load("final_spam_detection_pipeline.pkl")


st.title("Spam Email Detector")
st.markdown("""
Detect whether an email is spam or not using a trained machine learning model.
Adjust the detection sensitivity using the slider below.
""")


st.sidebar.title("Settings")
threshold = st.sidebar.slider(
    "Detection Sensitivity (Threshold)", 
    min_value=0.1, 
    max_value=0.9, 
    value=0.13,     step=0.01
)

st.subheader("Enter Email Text")
email_text = st.text_area("Paste the email content here:", "")


if st.button("Detect"):
    if email_text.strip():
        
        probabilities = pipeline.predict_proba([email_text])
        prediction = 1 if probabilities[0][1] > threshold else 0
        result = "Spam" if prediction == 1 else "Not Spam"
        confidence = probabilities[0][1] if prediction == 1 else probabilities[0][0]

        st.markdown(f"### Prediction: **{result}**")
        st.markdown(f"### Confidence: **{confidence:.2f}**")
    else:
        st.warning("Please enter some email content.")

st.sidebar.title("Example Emails")
example_emails = [
    "Congratulations! You've won a free lottery ticket.",
    "Meeting rescheduled to 3 PM tomorrow.",
    "Your account has been compromised. Verify your password here.",
    "Earn passive income while you sleep! Start today.",
]

selected_email = st.sidebar.selectbox("Select an example email:", example_emails)
if st.sidebar.button("Test Example"):
    st.text_area("Selected Email:", value=selected_email, height=150)
    probabilities = pipeline.predict_proba([selected_email])
    prediction = 1 if probabilities[0][1] > threshold else 0
    result = "Spam" if prediction == 1 else "Not Spam"
    confidence = probabilities[0][1] if prediction == 1 else probabilities[0][0]

    st.markdown(f"### Prediction: **{result}**")
    st.markdown(f"### Confidence: **{confidence:.2f}**")
