import streamlit as st
import pandas as pd
import joblib
import re
import plotly.express as px
import os
from PIL import Image


# --- 1. PAGE SETTINGS ---
st.set_page_config(
    page_title="Twitter AI Dashboard",
    page_icon="𝕏",
    layout="wide"
)


# --- 2. CUSTOM CSS ---
st.markdown("""
<style>
.stApp { background-color: #f5f8fa; }

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 2px 2px 15px rgba(0,0,0,0.05);
    text-align: center;
    border-left: 8px solid #1DA1F2;
}

.footer-custom {
    position: fixed;
    left: 0;
    bottom: 0;
    width: 100%;
    background-color: #1DA1F2;
    color: white;
    text-align: center;
    padding: 8px;
    font-weight: bold;
    z-index: 100;
}

.main .block-container {
    padding-bottom: 100px;
}
</style>
""", unsafe_allow_html=True)


# --- 3. SIDEBAR ---
with st.sidebar:

    try:
        image_path = os.path.join(
            os.path.dirname(__file__),
            "MYIMAGE.jpg"
        )

        image = Image.open(image_path)
        st.image(image, use_container_width=True)

    except Exception as e:
        st.warning(f"Image not found: {e}")


    st.title("Project Developer")

    st.info("""
**Name:**  
ODEKU PRECIOUS ISRAEL

**Matric Number:**  
22/47CS/2049
""")


    st.markdown("---")

    st.write(
        "𝕏 Twitter (X) Sentiment AI using Machine Learning "
        "to classify social media language."
    )



# --- 4. LOAD MODEL AND VECTORIZER ---

@st.cache_resource
def load_assets():

    try:
        model = joblib.load(
            "twitter_sentiment_model.pkl"
        )

        vectorizer = joblib.load(
            "twitter_vectorizer.pkl"
        )

        return model, vectorizer

    except Exception:
        return None, None



model, vectorizer = load_assets()



# --- TEXT PREPROCESSING ---

def preprocess_twitter(text):

    text = str(text).lower()

    text = re.sub(
        r'@[A-Za-z0-9_]+',
        '',
        text
    )

    text = re.sub(
        r'https?://\S+|www\.\S+',
        '',
        text
    )

    text = re.sub(
        r'[^a-zA-Z\s]',
        '',
        text
    )

    return text.strip()



# --- LABEL CONVERSION ---

def get_label(prediction):

    try:
        val = int(prediction)

    except:
        val = int(prediction[0])


    mapping = {

        -1: "Negative 😡",

        0: "Neutral 😐",

        1: "Positive 😊"
    }


    return mapping.get(
        val,
        "Unknown"
    )



# --- 5. MAIN PAGE ---

st.markdown(
    "<h1 style='text-align:center;color:#1DA1F2;'>🐦 Twitter Sentiment Analysis AI</h1>",
    unsafe_allow_html=True
)



if model is None or vectorizer is None:

    st.error(
        "Model files missing! Put twitter_sentiment_model.pkl and twitter_vectorizer.pkl inside the project folder."
    )


else:


    tab1, tab2 = st.tabs(
        [
            "🎯 Single Prediction",
            "📊 Batch Analysis"
        ]
    )



    # ---------------- SINGLE PREDICTION ----------------

    with tab1:

        st.subheader(
            "Analyze a Single Tweet"
        )


        tweet_input = st.text_area(
            "What's happening?",
            placeholder="Enter a tweet to classify..."
        )


        if st.button(
            "Predict Sentiment",
            use_container_width=True
        ):


            if tweet_input:


                cleaned = preprocess_twitter(
                    tweet_input
                )


                vector = vectorizer.transform(
                    [cleaned]
                )


                prediction = model.predict(
                    vector
                )[0]


                sentiment = get_label(
                    prediction
                )


                st.markdown(
                    f"""
                    <div class='metric-card'>

                    <h5>AI CLASSIFICATION</h5>

                    <h2 style='color:#1DA1F2;'>
                    {sentiment}
                    </h2>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


            else:

                st.warning(
                    "Please enter text first!"
                )



    # ---------------- BATCH ANALYSIS ----------------


    with tab2:


        st.subheader(
            "Batch Dataset Processing"
        )


        file = st.file_uploader(
            "Upload Twitter CSV",
            type="csv"
        )


        if file:


            df = pd.read_csv(file)


            st.write(
                "Dataset Preview:"
            )

            st.dataframe(
                df.head()
            )


            columns = df.columns.tolist()


            target_col = st.selectbox(
                "Select tweet text column:",
                columns
            )



            if st.button(
                "Run AI Analysis",
                use_container_width=True
            ):


                with st.spinner(
                    "AI analyzing..."
                ):


                    text_data = (

                        df[target_col]
                        .astype(str)
                        .apply(preprocess_twitter)

                    )


                    # Remove empty texts

                    text_data = text_data[
                        text_data.str.strip() != ""
                    ]


                    if len(text_data) == 0:


                        st.error(
                            "No valid tweets found. Select the correct text column."
                        )

                        st.stop()



                    X = vectorizer.transform(
                        text_data
                    )


                    predictions = model.predict(
                        X
                    )



                    result = pd.DataFrame({

                        "Tweet": text_data,

                        "Sentiment": [
                            get_label(p)
                            for p in predictions
                        ]

                    })



                st.success(
                    "Analysis completed!"
                )



                col1, col2 = st.columns(2)



                with col1:

                    st.write(
                        "### Sentiment Counts"
                    )

                    st.write(
                        result["Sentiment"].value_counts()
                    )



                with col2:


                    fig = px.pie(

                        result,

                        names="Sentiment",

                        hole=0.4

                    )


                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )



                st.dataframe(
                    result,
                    use_container_width=True
                )



                csv = result.to_csv(
                    index=False
                ).encode("utf-8")


                st.download_button(

                    "📥 Download Results",

                    data=csv,

                    file_name="twitter_sentiment_results.csv"

                )




# --- FOOTER ---

st.markdown(
"""
<div class="footer-custom">

Developed by: ODEKU PRECIOUS ISRAEL |
Matric No: 22/47CS/2049 |
Kwara State University, Computer Science Dept.

</div>
""",
unsafe_allow_html=True
)