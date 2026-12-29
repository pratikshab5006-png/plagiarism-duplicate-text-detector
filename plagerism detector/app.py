
import sys
from streamlit import runtime
from streamlit.web import cli as stcli

if __name__ == "__main__" and not runtime.exists():
    sys.argv = ["streamlit", "run", __file__]
    sys.exit(stcli.main())
import re
import string
import docx
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Set Streamlit Page Config
st.set_page_config(
    page_title="Plagiarism & Duplicate Text Detector",
    page_icon="🔍",
    layout="wide",
)


# --- FUNCTION 1: FILE TEXT EXTRACTION ---
def extract_text_from_file(uploaded_file):
    """Extracts raw text from .txt, .pdf, or .docx files."""
    if uploaded_file.name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8")

    elif uploaded_file.name.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text

    elif uploaded_file.name.endswith(".docx"):
        doc = docx.Document(uploaded_file)
        text = "\n".join([para.text for para in doc.paragraphs])
        return text

    return ""


# --- FUNCTION 2: NLP TEXT PREPROCESSING ---
def preprocess_text(text):
    """Cleans text by lowercasing and removing punctuation/extra spaces."""
    text = text.lower()  # Convert to lowercase
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )  # Remove punctuation
    text = re.sub(r"\s+", " ", text).strip()  # Remove extra whitespace
    return text


# --- FUNCTION 3: SIMILARITY CALCULATION ---
def calculate_similarity(doc1, doc2):
    """Computes TF-IDF vectors and Cosine Similarity score."""
    clean1 = preprocess_text(doc1)
    clean2 = preprocess_text(doc2)

    if not clean1 or not clean2:
        return 0.0

    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer()

    # Calculate TF-IDF matrix
    tfidf_matrix = vectorizer.fit_transform([clean1, clean2])

    # Calculate Cosine Similarity
    similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    score = similarity_matrix[0][0] * 100

    return round(score, 2)


# --- USER INTERFACE (STREAMLIT) ---
st.title("🔍 Plagiarism & Duplicate Text Detector")
st.write(
    "Check textual similarity between two documents using **TF-IDF Vectorization** and **Cosine Similarity**."
)
st.markdown("---")

# Input Mode Tabs
tab1, tab2 = st.tabs(
    ["📄 Text Comparison (Copy & Paste)", "📁 File Upload (.txt, .pdf, .docx)"]
)

doc_a_text = ""
doc_b_text = ""

# --- TAB 1: COPY & PASTE TEXT ---
with tab1:
    col1, col2 = st.columns(2)
    with col1:
        text_a = st.text_area(
            "Enter Document A Text:",
            height=250,
            placeholder="Paste original text here...",
        )
    with col2:
        text_b = st.text_area(
            "Enter Document B Text:",
            height=250,
            placeholder="Paste target text here...",
        )

    if text_a and text_b:
        doc_a_text = text_a
        doc_b_text = text_b

# --- TAB 2: FILE UPLOADER ---
with tab2:
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        file1 = st.file_uploader(
            "Upload Document A", type=["txt", "pdf", "docx"]
        )
    with col_f2:
        file2 = st.file_uploader(
            "Upload Document B", type=["txt", "pdf", "docx"]
        )

    if file1 and file2:
        doc_a_text = extract_text_from_file(file1)
        doc_b_text = extract_text_from_file(file2)

# --- RESULTS PROCESSING ---
st.markdown("---")
if st.button("🚀 Analyze Similarity", type="primary"):
    if not doc_a_text or not doc_b_text:
        st.error(
            "Please provide text or upload files in both fields before running analysis."
        )
    else:
        # Compute Score
        score = calculate_similarity(doc_a_text, doc_b_text)

        # Display Score Card
        st.subheader("📊 Analysis Results")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric(label="Similarity Score", value=f"{score}%")

        with res_col2:
            st.progress(score / 100)

            # Categorize Risk
            if score < 20:
                st.success("✅ **Low Similarity (Safe)**: The content is highly original.")
            elif 20 <= score <= 50:
                st.warning(
                    "⚠️ **Moderate Similarity**: Noticeable overlap detected. Manual review suggested."
                )
            else:
                st.error(
                    "🚨 **High Plagiarism Risk**: Significant duplicate content detected!"
                )

        # Display Preprocessed Comparison Insights
        with st.expander("🔎 View Text Preprocessing Breakdown"):
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Cleaned Document A:")
                st.write(preprocess_text(doc_a_text))
            with c2:
                st.caption("Cleaned Document B:")
                st.write(preprocess_text(doc_b_text))