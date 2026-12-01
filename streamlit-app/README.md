# AI-Powered Video-RAG Badminton Coach

A Streamlit web application that validates uploaded badminton practice clips, extracts frames and keyframes, measures joint angles with MediaPipe Pose, retrieves coaching notes and drills via vector retrieval, and generates structured feedback using Gemini (`gemini-2.5-flash`) with a deterministic fallback mode.

## Features
- **Clean White & Teal Top-Bar UI:** Top navigation bar (`Video Analysis`, `Dashboard`, `Progress`, `AI Drills`, `Settings`) without a sidebar.
- **5-Stage Coaching Pipeline:** Video validation, frame & keyframe extraction, MediaPipe pose & joint angle analysis, knowledge-base retrieval, and structured coaching feedback.
- **Session Tracking:** Stores run history in `st.session_state` and saves run frames under `streamlit-app/storage/runs/`.

## Quick Start
```bash
cd streamlit-app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py