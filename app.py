import os
import io
import re
import math
import time
import textwrap
import pandas as pd
import numpy as np
import streamlit as st

# NLP & retrieval
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# OpenAI client (>=1.0)
from openai import OpenAI

# ---------- Setup ----------
st.set_page_config(page_title="Review Radar — AI Reputation Manager", layout="wide")

# Download VADER once
nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()

# Read API key from Streamlit secrets or env
OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))

def get_client():
    if not OPENAI_API_KEY:
        return None
    return OpenAI(api_key=OPENAI_API_KEY)

client = get_client()

# ---------- Helpers ----------
POSSIBLE_REASON_COLS = ["reason", "churn reason", "cancellation reason", "category", "group", "type"]
POSSIBLE_COMMENT_COLS = ["comment", "feedback", "notes", "reason detail", "message", "text", "description"]
POSSIBLE_PLAN_COLS = ["plan", "product", "sku", "package"]
POSSIBLE_CREATED_COLS = ["created", "start", "signed_up", "started"]
POSSIBLE_CANCELLED_COLS = ["cancelled", "canceled", "ended", "churned"]

def guess_col(df, candidates):
    cols = [c for c in df.columns]
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        for k, v in lower_map.items():
            if cand in k:
                return v
    return None

def clean_text(x):
    if not isinstance(x, str):
        return ""
    return re.sub(r"\s+", " ", x.strip())

def sentiment_label(s):
    if s >= 0.2: return "positive"
    if s <= -0.2: return "negative"
    return "neutral"

def overall_star_rating(vader_scores):
    # Map compound [-1,1] to [1,5] nonlinearly but simple
    vals = [(s + 1) * 2 for s in vader_scores]  # maps -1..1 -> 0..4
    stars = [min(5, max(1, round(v + 1))) for v in vals]  # -> 1..5
    if not stars: return 3.0
    return round(sum(stars) / len(stars), 1)

def batch_texts(texts, max_chars=12000):
    """Yield batches of texts not exceeding model token limits (approx by chars)."""
    buff, size = [], 0
    for t in texts:
        t = t.strip()
        if not t: continue
        if size + len(t) > max_chars and buff:
            yield buff
            buff, size = [t], len(t)
        else:
            buff.append(t)
            size += len(t)
    if buff: 
        yield buff

def call_openai_summary(prompt):
    if not client:
        return "⚠️ No OpenAI API key configured."
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

def make_customers_say(comments):
    # Summarize in batches then meta-summarize
    summaries = []
    for batch in batch_texts(comments, max_chars=12000):
        prompt = f"""
You are an AI analyst. Summarize the following customer feedback in 4-6 concise sentences like Amazon's "Customers say" section.
Write in neutral tone, mention both positives and negatives, and note "mixed" areas.

Feedback:
{chr(10).join(batch)}
"""
        summaries.append(call_openai_summary(prompt))
    meta_prompt = f"""
Combine and refine these partial summaries into one cohesive "Customers say" paragraph (4-6 sentences). Keep it neutral and concise.

Parts:
{chr(10).join(f"- {s}" for s in summaries)}
"""
    return call_openai_summary(meta_prompt)

def summarize_polar_items(comments):
    prompt = f"""
From the feedback below, list:
1) Top 3-5 complaints (bulleted, short)
2) Top 3-5 positives (bulleted, short)
3) 3 high-impact next steps for the merchant (bulleted, imperative verbs)

Keep it concise and actionable.

Feedback:
{chr(10).join(comments[:800])}
"""
    return call_openai_summary(prompt)

def summarize_reason(reason_name, pos, neu, neg, sample_comments):
    prompt = f"""
Reason group: {reason_name}

Given these example comments, write:
- One 2–3 sentence neutral summary of what customers say about this reason
- Then list 3 concise action suggestions

Comments:
{chr(10).join(sample_comments[:200])}

Also reflect the polarity: {len(pos)} positive, {len(neu)} neutral, {len(neg)} negative.
"""
    return call_openai_summary(prompt)

def retrieve_and_answer(query, comments):
    # TF-IDF retrieval
    docs = [clean_text(c) for c in comments if clean_text(c)]
    if not docs:
        return "No comments to search.", []
    vect = TfidfVectorizer(stop_words="english", min_df=1)
    X = vect.fit_transform(docs)
    qv = vect.transform([query])
    sims = cosine_similarity(qv, X).ravel()
    idx = sims.argsort()[::-1][:12]
    hits = [docs[i] for i in idx if sims[i] > 0]
    context = "\n- " + "\n- ".join(hits[:10])

    prompt = f"""
You are an AI assistant answering questions using ONLY the provided customer comments.
User query: "{query}"

Relevant comments:
{context}

Answer briefly (3–6 sentences). If competitors or features are asked, extract names and counts if visible.
"""
    answer = call_openai_summary(prompt)
    return answer, hits[:6]

# ---------- UI ----------
st.title("Review Radar — AI Reputation Manager (Amazon-style)")

st.markdown(
    "Upload a CSV of customer feedback (e.g., churn survey). "
    "The app will generate an **Amazon-like 'Customers say'** summary, "
    "**top complaints/positives/next steps**, drill-down by reason, and a **searchable AI Q&A**."
)

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if not uploaded:
    st.info("Tip: Your CSV should include a comment/feedback column and (optionally) a reason/category column.")
    st.stop()

df = pd.read_csv(uploaded)
df_display = df.copy()
for c in df_display.columns:
    if df_display[c].dtype == object:
        df_display[c] = df_display[c].astype(str).str.slice(0, 60)
st.dataframe(df_display.head(10), use_container_width=True)

# Column detection + overrides
reason_col_guess = guess_col(df, POSSIBLE_REASON_COLS)
comment_col_guess = guess_col(df, POSSIBLE_COMMENT_COLS)
plan_col_guess = guess_col(df, POSSIBLE_PLAN_COLS)

st.subheader("Choose columns (auto-detected, you can adjust)")
col1, col2, col3 = st.columns(3)
with col1:
    reason_col = st.selectbox("Reason / Category column", [None] + list(df.columns), index=( [None]+list(df.columns) ).index(reason_col_guess) if reason_col_guess in df.columns else 0)
with col2:
    comment_col = st.selectbox("Comment / Feedback column", [None] + list(df.columns), index=( [None]+list(df.columns) ).index(comment_col_guess) if comment_col_guess in df.columns else 0)
with col3:
    plan_col = st.selectbox("Plan / Product column (optional)", [None] + list(df.columns), index=( [None]+list(df.columns) ).index(plan_col_guess) if plan_col_guess in df.columns else 0)

if comment_col is None:
    st.error("Please select the comment/feedback column.")
    st.stop()

df[comment_col] = df[comment_col].fillna("").astype(str)
if reason_col:
    df[reason_col] = df[reason_col].fillna("Unspecified").astype(str)
else:
    df["__ReasonAuto__"] = "All feedback"
    reason_col = "__ReasonAuto__"

# Sentiment
compounds = df[comment_col].apply(lambda x: sia.polarity_scores(x)["compound"] if isinstance(x, str) else 0.0)
labels = compounds.apply(sentiment_label)
df["__sentiment__"] = labels
overall = overall_star_rating(compounds.tolist())

st.subheader("Overall")
m1, m2 = st.columns(2)
with m1:
    st.metric("Overall rating (AI, out of 5)", f"{overall} ⭐")
with m2:
    st.write(
        f"**Sentiment mix:** "
        f"{(labels=='positive').mean():.0%} positive · "
        f"{(labels=='neutral').mean():.0%} neutral · "
        f"{(labels=='negative').mean():.0%} negative"
    )

# Customers say (LLM)
st.subheader("Customers say")
all_comments = [clean_text(x) for x in df[comment_col].tolist() if clean_text(x)]
if client:
    with st.spinner("Generating AI summary..."):
        cust = make_customers_say(all_comments)
else:
    cust = "⚠️ Add your OPENAI_API_KEY in Streamlit secrets to enable AI summaries."
st.write(cust)

# Top complaints / positives / next steps (LLM)
st.subheader("Highlights & Actions")
if client:
    with st.spinner("Extracting top complaints, positives, and actions..."):
        trio = summarize_polar_items(all_comments)
    st.markdown(trio)
else:
    st.info("AI not enabled. Set OPENAI_API_KEY to generate highlights & actions.")

# Learn more chips (top reason groups)
st.subheader("Learn more")
reason_counts = df.groupby(reason_col).size().sort_values(ascending=False)
top_reasons = reason_counts.head(6).index.tolist()

chip_cols = st.columns(len(top_reasons))
for i, r in enumerate(top_reasons):
    with chip_cols[i]:
        st.link_button(r, f"#reason-{i}")

st.markdown("---")

# Drill-down sections
for i, r in enumerate(top_reasons):
    anchor = f"reason-{i}"
    st.markdown(f"<div id='{anchor}'></div>", unsafe_allow_html=True)
    st.markdown(f"### {r}")

    sub = df[df[reason_col] == r]
    pos = sub[sub["__sentiment__"] == "positive"][comment_col].tolist()
    neu = sub[sub["__sentiment__"] == "neutral"][comment_col].tolist()
    neg = sub[sub["__sentiment__"] == "negative"][comment_col].tolist()

    st.write(f"**{len(sub)} mentions** — {len(pos)} positive · {len(neu)} neutral · {len(neg)} negative")

    # AI summary for this reason
    if client:
        with st.spinner("Summarizing this reason..."):
            sample = (pos[:3] + neg[:3] + neu[:3])
            reason_summary = summarize_reason(r, pos, neu, neg, sample)
        st.markdown(reason_summary)
    else:
        st.info("AI not enabled. Set OPENAI_API_KEY to summarize this reason.")

    # Show top examples
    with st.expander("See comment snippets"):
        def show_examples(title, items):
            st.markdown(f"**{title}**")
            for t in items[:3]:
                st.write(f"• {t}")
        show_examples("Positive", pos)
        show_examples("Negative", neg)
        show_examples("Neutral", neu)

    st.markdown("---")

# Search bot
st.subheader("Looking for specific info?")
q = st.text_input("Ask about competitors, features, onboarding, pricing, etc.")
if q:
    ans, hits = retrieve_and_answer(q, all_comments)
    st.markdown(f"**AI Answer:** {ans}")
    with st.expander("Context used"):
        for h in hits:
            st.write(f"• {h}")

st.caption("Tip: Works best when your CSV has a clear comment/feedback column and a reason/category column.")
