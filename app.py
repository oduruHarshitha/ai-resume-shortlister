"""Streamlit app: rank resumes against a job description.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from resume_shortlister import Shortlister, extract_text, parse_resume

st.set_page_config(page_title="AI Resume Shortlister", page_icon="📄", layout="wide")

MODEL_PATH = os.environ.get("SHORTLISTER_MODEL", "models/shortlister.joblib")
SAMPLES = Path("samples")
ACCENT, MUTED = "#2a6fdb", "#b4bac4"


@st.cache_resource(show_spinner=False)
def load_shortlister(path: str) -> Shortlister:
    return Shortlister.load(path) if Path(path).exists() else Shortlister()


def ranking_chart(df: pd.DataFrame) -> go.Figure:
    top = df.head(15).iloc[::-1]  # best candidate on top
    fig = go.Figure(
        go.Bar(
            x=top["score"], y=top["candidate"], orientation="h",
            marker_color=[ACCENT if s else MUTED for s in top["shortlisted"]],
            text=[f"{v:.0%}" for v in top["score"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 1.12], visible=False)
    fig.update_yaxes(showgrid=False, ticks="")
    fig.update_layout(height=max(220, 34 * len(top) + 40), margin=dict(l=0, r=10, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


st.title("📄 AI Resume Shortlister")
st.caption("Paste a job description, add resumes (PDF, DOCX or TXT) and get a ranked shortlist with the "
           "reasons behind every score.")

shortlister = load_shortlister(MODEL_PATH)
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Shortlist threshold", 0.1, 0.9, 0.5, 0.05,
                          help="Candidates scoring at or above this are marked as shortlisted.")
    if shortlister.is_trained:
        acc = shortlister.metrics.get("test_accuracy")
        st.success("Trained model loaded" + (f" (test accuracy {acc:.0%} from its training run)" if acc else ""))
    else:
        st.info("No trained model found - using the transparent rule-based score. "
                "Train one with `python -m resume_shortlister.train` (see README).")

default_jd = (SAMPLES / "job_description.txt").read_text() if (SAMPLES / "job_description.txt").exists() else ""
col_jd, col_cv = st.columns(2)
with col_jd:
    st.subheader("1. Job description")
    jd_file = st.file_uploader("Upload a job description (optional)", type=["txt", "pdf", "docx"], key="jd_file")
    jd_text = st.text_area("Job description", value=default_jd, height=260)
    if jd_file is not None:
        jd_text = extract_text(jd_file)
        st.caption(f"Using the uploaded file '{jd_file.name}'.")
with col_cv:
    st.subheader("2. Resumes")
    uploads = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    use_samples = st.checkbox("Also include the bundled sample resumes", value=not uploads,
                              disabled=not (SAMPLES / "resumes").exists())

if st.button("Rank candidates", type="primary"):
    entries = []  # (label, text)
    for f in uploads or []:
        try:
            entries.append((Path(f.name).stem, extract_text(io.BytesIO(f.getvalue()), filename=f.name)))
        except Exception as err:  # unreadable / unsupported file
            st.warning(f"Could not read {f.name}: {err}")
    if use_samples and (SAMPLES / "resumes").exists():
        for path in sorted((SAMPLES / "resumes").glob("*.txt")):
            entries.append((path.stem, path.read_text()))
    if not jd_text.strip() or not entries:
        st.error("Please provide a job description and at least one resume.")
    else:
        st.session_state["parsed"] = (jd_text, [(label, parse_resume(text)) for label, text in entries])

if "parsed" in st.session_state:
    jd, parsed = st.session_state["parsed"]
    labels = [f"{label} ({resume.name})" if resume.name != "Unknown" else label for label, resume in parsed]
    ranking = shortlister.rank(jd, [r for _, r in parsed], labels=labels, threshold=threshold)

    m1, m2, m3 = st.columns(3)
    m1.metric("Candidates", len(ranking))
    m2.metric("Shortlisted", int(ranking["shortlisted"].sum()))
    m3.metric("Top score", f"{ranking['score'].max():.0%}")

    st.subheader("Ranking")
    st.plotly_chart(ranking_chart(ranking))
    st.caption("Blue = shortlisted, grey = below the threshold.")

    show = ranking.copy()
    show["score"] = (show["score"] * 100).round(1)
    show["skill_match"] = (show["skill_match"] * 100).round(0)
    st.dataframe(
        show[["rank", "candidate", "score", "shortlisted", "skill_match", "years_experience",
              "education", "matched_skills", "missing_skills", "email"]],
        hide_index=True,
        column_config={"score": "score (%)", "skill_match": "skill match (%)"},
    )

    st.subheader("Why each candidate scored the way they did")
    resumes_by_label = dict(zip(labels, [r for _, r in parsed]))
    for _, row in ranking.iterrows():
        with st.expander(f"#{row['rank']}  {row['candidate']}  -  {row['score']:.0%}"):
            a, b = st.columns(2)
            a.markdown("**Matched skills**\n\n" + (row["matched_skills"] or "none"))
            b.markdown("**Missing skills**\n\n" + (row["missing_skills"] or "none"))
            st.json(resumes_by_label[row["candidate"]].to_dict(), expanded=False)

    d1, d2 = st.columns(2)
    d1.download_button("Download ranking (CSV)", ranking.to_csv(index=False), "ranking.csv", "text/csv")
    d2.download_button(
        "Download structured resume data (JSON)",
        json.dumps({lab: r.to_dict() for lab, r in zip(labels, [r for _, r in parsed])}, indent=2),
        "structured_resumes.json", "application/json",
    )
