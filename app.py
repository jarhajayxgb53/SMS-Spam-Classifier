import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import re
from datetime import datetime, timezone
import csv
import io

st.set_page_config(
    page_title="Spam Detector",
    page_icon="📩",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      /* App background */
      .stApp {
        background: radial-gradient(1200px 600px at 20% 0%, rgba(99, 102, 241, 0.18), transparent 60%),
                    radial-gradient(900px 500px at 90% 10%, rgba(16, 185, 129, 0.14), transparent 55%),
                    linear-gradient(180deg, rgba(15, 23, 42, 0.04), rgba(15, 23, 42, 0.00));
      }

      /* Reduce top padding a bit */
      .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 880px; }

      /* Headline */
      .hero-title { font-size: 2.05rem; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 0.35rem; }
      .hero-subtitle { color: rgba(17, 24, 39, 0.72); font-size: 1.02rem; margin-bottom: 1.25rem; }

      /* Card look */
      .card {
        background: rgba(255, 255, 255, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 16px;
        padding: 18px 18px 14px 18px;
        box-shadow: 0 10px 30px rgba(2, 6, 23, 0.06);
        backdrop-filter: blur(8px);
      }

      /* Make the main button feel primary */
      div.stButton > button {
        border-radius: 12px;
        padding: 0.7rem 1rem;
        font-weight: 700;
      }

      /* Subtle footer */
      .footer {
        color: rgba(17, 24, 39, 0.55);
        font-size: 0.9rem;
        margin-top: 1.25rem;
      }

      /* Small pills for stats */
      .pill {
        display: inline-block;
        padding: 0.20rem 0.55rem;
        border-radius: 999px;
        border: 1px solid rgba(148, 163, 184, 0.45);
        background: rgba(255,255,255,0.55);
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
        font-size: 0.85rem;
        color: rgba(17, 24, 39, 0.78);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

ps = PorterStemmer()
def transform_text(text):
    text = text.lower()  # for lower case
    text = nltk.word_tokenize(text)  # this will tokenize the sentence
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    # copying y list into text 
    # text = y  this method for copying a list is wrong. when we change y then it also effect text

    text = y[:]  # this is the correct method
    y.clear()  # cleaning y

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            
            y.append(ps.stem(i))
    
    return " ".join(y)
  
@st.cache_resource(show_spinner=False)
def load_artifacts():
    tfidf_local = pickle.load(open("vectorizer.pkl", "rb"))
    model_local = pickle.load(open("model.pkl", "rb"))
    return tfidf_local, model_local

tfidf, model = load_artifacts()

if "history" not in st.session_state:
    st.session_state["history"] = []

def analyze_message(msg: str) -> dict:
    links = re.findall(r"(https?://\S+|www\.\S+)", msg, flags=re.IGNORECASE)
    words = re.findall(r"\b\w+\b", msg)
    letters = re.findall(r"[A-Za-z]", msg)
    upper = sum(1 for c in letters if c.isupper())
    upper_ratio = (upper / len(letters)) if letters else 0.0
    digits = sum(c.isdigit() for c in msg)
    excls = msg.count("!")
    qmarks = msg.count("?")
    return {
        "chars": len(msg),
        "words": len(words),
        "links": len(links),
        "digits": digits,
        "upper_ratio": upper_ratio,
        "excls": excls,
        "qmarks": qmarks,
    }

def try_explain(vector_input, top_k: int = 10):
    if not hasattr(model, "coef_") or not hasattr(tfidf, "get_feature_names_out"):
        return None
    coef = getattr(model, "coef_", None)
    if coef is None:
        return None

    try:
        feature_names = tfidf.get_feature_names_out()
    except Exception:
        return None

    # Pick the coefficient row corresponding to class "1" if possible.
    row = None
    if hasattr(model, "classes_"):
        try:
            classes = list(model.classes_)
            if 1 in classes and len(coef.shape) == 2 and coef.shape[0] == len(classes):
                row = coef[classes.index(1)]
        except Exception:
            row = None

    if row is None:
        row = coef[0] if len(coef.shape) == 2 else coef

    vec = vector_input.tocsr()
    nz = vec.nonzero()[1]
    if nz.size == 0:
        return None

    # Contribution approximation for linear models: tfidf_value * class_weight
    contrib = (vec[:, nz].toarray().ravel()) * (row[nz])
    pairs = list(zip(nz.tolist(), contrib.tolist()))
    pairs.sort(key=lambda x: x[1], reverse=True)

    top = pairs[:top_k]
    bottom = sorted(pairs, key=lambda x: x[1])[:top_k]

    def to_items(items):
        out = []
        for idx, score in items:
            token = str(feature_names[idx])
            out.append((token, float(score)))
        return out

    return {"top_spam": to_items(top), "top_not_spam": to_items(bottom)}

with st.sidebar:
    st.markdown("### About")
    st.write(
        "Paste an **SMS** or **email** message to estimate whether it's spam. "
        "This app runs your pre-trained model locally."
    )
    st.markdown("### Settings")
    show_confidence = st.toggle("Show confidence", value=True)
    show_stats = st.toggle("Show live message stats", value=True)
    show_explain = st.toggle("Show “why” explanation (if available)", value=False)
    threshold = st.slider("Spam threshold", 0.05, 0.95, 0.50, 0.05, help="Used when confidence is available.")
    st.markdown("### Tips")
    st.caption("- Include the full text (links, numbers, etc.).")
    st.caption("- Short messages are harder to classify reliably.")
    st.markdown("### Try examples")
    example = st.selectbox(
        "Quick fill",
        [
            "— Select an example —",
            "Congratulations! You won a $1000 Walmart gift card. Click here to claim now.",
            "Hey, are we still meeting at 6pm?",
            "URGENT! Your account is suspended. Verify at http://bit.ly/xxx",
        ],
        key="example_select",
    )

st.markdown('<div class="hero-title">📩 Email/SMS Spam Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Professional, fast spam screening powered by your trained model.</div>',
    unsafe_allow_html=True,
)

def clear_inputs():
    st.session_state["message_input"] = ""
    st.session_state["example_select"] = "— Select an example —"

tab_single, tab_batch, tab_history = st.tabs(["Single message", "Batch (CSV)", "History"])

with tab_single:
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        with st.form("predict_form", clear_on_submit=False):
            input_sms = st.text_area(
                "Message",
                value=st.session_state.get(
                    "message_input",
                    "" if example == "— Select an example —" else example,
                ),
                placeholder="Paste or type the message here...",
                height=140,
                key="message_input",
            )

            if show_stats:
                stats = analyze_message(input_sms or "")
                st.markdown(
                    "".join(
                        [
                            f'<span class="pill">Chars: <b>{stats["chars"]}</b></span>',
                            f'<span class="pill">Words: <b>{stats["words"]}</b></span>',
                            f'<span class="pill">Links: <b>{stats["links"]}</b></span>',
                            f'<span class="pill">Digits: <b>{stats["digits"]}</b></span>',
                            f'<span class="pill">Upper: <b>{stats["upper_ratio"]:.0%}</b></span>',
                            f'<span class="pill">!: <b>{stats["excls"]}</b></span>',
                        ]
                    ),
                    unsafe_allow_html=True,
                )

            col1, col2, col3 = st.columns([1, 1, 1])
            with col1:
                submitted = st.form_submit_button("Predict")
            with col2:
                _ = st.form_submit_button("Clear", on_click=clear_inputs)
            with col3:
                sample_len = len((input_sms or "").strip())
                st.caption(f"Ready: **{sample_len}** chars")
        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        msg = (input_sms or "").strip()
        if not msg:
            st.warning("Please enter a message to classify.")
            st.stop()

        with st.spinner("Analyzing message..."):
            transformed_sms = transform_text(msg)
            vector_input = tfidf.transform([transformed_sms])
            result = int(model.predict(vector_input)[0])

            proba = None
            if hasattr(model, "predict_proba") and show_confidence:
                try:
                    proba = float(model.predict_proba(vector_input)[0][1])
                except Exception:
                    proba = None

        if proba is not None:
            predicted_spam = proba >= float(threshold)
            label = 1 if predicted_spam else 0
        else:
            label = result

        st.markdown("### Result")
        if label == 1:
            st.error("**Spam detected**", icon="🚫")
        else:
            st.success("**Not spam**", icon="✅")

        if proba is not None and show_confidence:
            st.caption(f"Spam confidence: **{proba:.0%}** (threshold: **{threshold:.0%}**)")
            st.progress(min(max(proba, 0.0), 1.0))

        if show_explain:
            explanation = try_explain(vector_input, top_k=8)
            if explanation is None:
                st.info("Explanation isn’t available for this model type.")
            else:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Top spam indicators**")
                    for token, score in explanation["top_spam"]:
                        st.write(f"- `{token}`  ({score:+.3f})")
                with c2:
                    st.markdown("**Top not-spam indicators**")
                    for token, score in explanation["top_not_spam"]:
                        st.write(f"- `{token}`  ({score:+.3f})")

        with st.expander("Show preprocessed text"):
            st.code(transformed_sms)

        st.session_state["history"].insert(
            0,
            {
                "timestamp": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                "label": "Spam" if label == 1 else "Not Spam",
                "confidence": None if proba is None else round(proba, 4),
                "message_preview": (msg[:90] + "…") if len(msg) > 90 else msg,
            },
        )
        st.toast("Saved to history.", icon="📝")

with tab_batch:
    st.markdown("### Batch classify (CSV)")
    st.caption("Upload a CSV and choose the message column to classify multiple rows at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        raw = uploaded.read().decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(raw))
        rows = list(reader)
        if not rows:
            st.error("CSV looks empty.")
        else:
            header = rows[0]
            if len(header) == 1:
                st.warning("Your CSV seems to have only 1 column. That’s fine—select it below.")
            col_name = st.selectbox("Message column", header, index=0)
            limit = st.slider("Max rows to process", 10, 2000, 200, 10)

            if st.button("Run batch classification"):
                idx = header.index(col_name)
                data_rows = rows[1 : 1 + int(limit)]
                out_rows = []

                with st.spinner("Running predictions..."):
                    for r in data_rows:
                        msg = (r[idx] if idx < len(r) else "").strip()
                        transformed = transform_text(msg) if msg else ""
                        if msg:
                            vec = tfidf.transform([transformed])
                            pred = int(model.predict(vec)[0])
                            prob = None
                            if hasattr(model, "predict_proba"):
                                try:
                                    prob = float(model.predict_proba(vec)[0][1])
                                except Exception:
                                    prob = None
                        else:
                            pred, prob = 0, None

                        if prob is not None:
                            pred = 1 if prob >= float(threshold) else 0

                        out_rows.append(
                            {
                                **{header[i]: (r[i] if i < len(r) else "") for i in range(len(header))},
                                "spam_label": "Spam" if pred == 1 else "Not Spam",
                                "spam_confidence": "" if prob is None else f"{prob:.4f}",
                            }
                        )

                st.success(f"Done. Processed **{len(out_rows)}** rows.")
                st.dataframe(out_rows, use_container_width=True, hide_index=True)

                out_csv = io.StringIO()
                writer = csv.DictWriter(out_csv, fieldnames=list(out_rows[0].keys()))
                writer.writeheader()
                writer.writerows(out_rows)
                st.download_button(
                    "Download results CSV",
                    data=out_csv.getvalue().encode("utf-8"),
                    file_name="spam_results.csv",
                    mime="text/csv",
                )

with tab_history:
    st.markdown("### Prediction history")
    if not st.session_state["history"]:
        st.info("No predictions yet. Run a classification in the **Single message** tab.")
    else:
        st.dataframe(st.session_state["history"], use_container_width=True, hide_index=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Clear history"):
                st.session_state["history"] = []
                st.rerun()
        with c2:
            hist_csv = io.StringIO()
            writer = csv.DictWriter(
                hist_csv,
                fieldnames=["timestamp", "label", "confidence", "message_preview"],
            )
            writer.writeheader()
            writer.writerows(st.session_state["history"])
            st.download_button(
                "Download history CSV",
                data=hist_csv.getvalue().encode("utf-8"),
                file_name="spam_history.csv",
                mime="text/csv",
            )

st.markdown(
    '<div class="footer">This tool provides an automated estimate and may be incorrect. '
    "Always verify suspicious links and requests.</div>",
    unsafe_allow_html=True,
)

    

