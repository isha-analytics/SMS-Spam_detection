import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SMS Shield",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #172554, #1e3a8a);
    color: white;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stSidebar"] * {
    color: white;
}
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: white;
}
.subtitle {
    color: #cbd5e1;
    font-size: 16px;
}
.metric-card {
    background: #1e293b;
    padding: 20px 10px;
    border-radius: 15px;
    border: 1px solid #334155;
    text-align: center;
}
.metric-value {
    font-size: 27px;
    font-weight: bold;
    color: #38bdf8;
}
.metric-label {
    color: #cbd5e1;
    font-size: 14px;
}
.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 12px;
}
.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
}
.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
model = joblib.load("svm_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")


# ---------------- DATASET COUNTS ----------------
ham_count = 4516
spam_count = 653
total_count = ham_count + spam_count


# ---------------- MODEL METRICS ----------------
accuracy = 97.97
precision = 98.25
recall = 85.50
f1 = 91.43
auc = 99.35

# Confusion matrix: Actual rows, predicted columns
cm = np.array([
    [901, 2],
    [19, 112]
])


# ---------------- SIDEBAR ----------------
st.sidebar.title("🛡️ SMS SHIELD")
st.sidebar.caption("Machine Learning Spam Detection")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home Dashboard", "📊 Model Performance", "📩 Predict SMS"]
)

st.sidebar.divider()
st.sidebar.info("Powered by Support Vector Machine (SVM)")


# ==================================================
# HOME DASHBOARD
# ==================================================

if page == "🏠 Home Dashboard":

    st.markdown(
        '<p class="main-title">SMS Spam Detection Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Understand and detect unwanted SMS messages using Machine Learning.</p>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-label">Total Messages</div>
        <div class="metric-value">{total_count:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-label">Ham Messages</div>
        <div class="metric-value">{ham_count:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-label">Spam Messages</div>
        <div class="metric-value">{spam_count:,}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.subheader("📊 SMS Dataset Analysis")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.markdown("#### Message Distribution")

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.pie(
            [ham_count, spam_count],
            labels=["Ham", "Spam"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#14b8a6", "#f97316"],
            textprops={"color": "white"},
            wedgeprops={"edgecolor": "#0f172a", "linewidth": 2}
        )

        fig.patch.set_facecolor("#1e293b")
        ax.set_facecolor("#1e293b")
        ax.set_title("Ham vs Spam Messages", color="white")

        st.pyplot(fig)
        plt.close(fig)

    with chart_col2:

        st.markdown("#### Message Count Comparison")

        fig, ax = plt.subplots(figsize=(5, 4))

        bars = ax.bar(
            ["Ham", "Spam"],
            [ham_count, spam_count],
            color=["#14b8a6", "#f97316"],
            width=0.5
        )

        ax.set_title("Total Messages", color="white")
        ax.set_ylabel("Number of Messages", color="white")
        ax.tick_params(colors="white")

        ax.spines["bottom"].set_color("white")
        ax.spines["left"].set_color("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_facecolor("#1e293b")
        fig.patch.set_facecolor("#1e293b")

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height(),
                f'{int(bar.get_height()):,}',
                ha="center",
                color="white"
            )

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("🤖 About the Project")

    st.write("""
    This project uses Support Vector Machine (SVM) to classify SMS
    messages into two categories: Ham and Spam.

    **Technologies Used:**
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - TF-IDF Vectorization
    - Support Vector Machine
    - Streamlit
    """)


# ==================================================
# MODEL PERFORMANCE PAGE
# ==================================================

elif page == "📊 Model Performance":

    st.markdown(
        '<p class="main-title">Model Performance</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Evaluation results of the trained SVM classifier.</p>',
        unsafe_allow_html=True
    )

    st.write("")

    # PERFORMANCE CARDS
    metrics = [
        ("Accuracy", accuracy),
        ("Precision", precision),
        ("Recall", recall),
        ("F1 Score", f1),
        ("ROC-AUC", auc)
    ]

    cols = st.columns(5)

    for col, (name, value) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{name}</div>
                <div class="metric-value">{value:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    # CONFUSION MATRIX
    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.imshow(cm, cmap="magma")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Ham", "Spam"], color="white")
    ax.set_yticklabels(["Ham", "Spam"], color="white")

    ax.set_xlabel("Predicted Label", color="white")
    ax.set_ylabel("Actual Label", color="white")
    ax.set_title("SVM Confusion Matrix", color="white")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="white",
                fontsize=16,
                fontweight="bold"
            )

    fig.patch.set_facecolor("#1e293b")
    ax.set_facecolor("#1e293b")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("📌 Performance Interpretation")

    st.write("""
    - Accuracy measures the overall correct predictions.
    - Precision measures how many predicted spam messages were actually spam.
    - Recall measures how many actual spam messages were detected.
    - F1-score balances precision and recall.
    - ROC-AUC measures how well the model separates Ham and Spam messages.
    """)

    st.info(
        "The model achieved 97.97% accuracy and 99.35% ROC-AUC "
        "on the test dataset."
    )


# ==================================================
# PREDICT SMS PAGE
# ==================================================

elif page == "📩 Predict SMS":

    st.markdown(
        '<p class="main-title">📩 SMS Message Detection</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Enter your SMS message and let our SVM model classify it.</p>',
        unsafe_allow_html=True
    )

    st.write("")

    message = st.text_area(
        "Enter your SMS message:",
        placeholder="Example: Congratulations! You have won a free prize...",
        height=160
    )

    if st.button("🔍 Check Message", use_container_width=True):

        if message.strip() == "":
            st.warning("Please enter an SMS message first.")

        else:
            message_tfidf = tfidf.transform([message])
            prediction = model.predict(message_tfidf)

            st.divider()

            if prediction[0] == 1:
                st.error("🚨 SPAM MESSAGE DETECTED")
                st.write(
                    "This message has been classified as Spam. "
                    "Be careful before clicking links or sharing personal information."
                )

            else:
                st.success("✅ HAM MESSAGE DETECTED")
                st.write(
                    "This message has been classified as a normal message."
                )

    st.divider()

    st.caption(
        "SMS Shield | Text Classification using TF-IDF and SVM"
    )