# Review Radar — AI Reputation Manager

Upload a CSV of customer feedback and get an Amazon-style "Customers say" summary, top complaints/positives, drill-down by reason, and a searchable AI Q&A.

## Features
- Overall AI rating (out of 5) from sentiment
- "Customers say" paragraph (LLM)
- Top complaints, positives, and next steps (LLM)
- Learn more chips (top 5–6 reason groups) with per-reason summaries + snippets
- Search "Looking for specific info?" (retrieval + LLM)

## Run locally
pip install -r requirements.txt
export OPENAI_API_KEY=YOUR_KEY
streamlit run app.py

csharp
Copy code

## Deploy on Streamlit Cloud
- Create a new app from this GitHub repo.
- In **App settings → Secrets**, add:
OPENAI_API_KEY = "YOUR_KEY"

## Data
CSV should include a **comment/feedback** column and (optionally) a **reason/category** column. Other columns are ignored.
