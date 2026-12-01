# AI-Powered Video-RAG Badminton Coach

An end-to-end badminton coaching system that extracts pose landmarks and joint angles from practice clips, retrieves domain-specific coaching notes via Retrieval-Augmented Generation (RAG), and generates structured technique feedback and practice drill plans. The repository pairs an interactive **Streamlit** application (`streamlit-app/`) with a recruiter-facing **Flask** landing page (`vercel-flask/`).

---

## Architecture & Pipeline

1. **Video Validation & Frame Extraction:** Validates uploaded clips (`.mp4`, `.mov`, `.avi`) and samples frames and keyframes with OpenCV (`opencv-python-headless`) and NumPy.
2. **Pose & Joint Angle Estimation:** Runs MediaPipe `PoseLandmarker` across sampled frames to measure elbow and knee extension angles and highlight keyframes.
3. **Coaching Knowledge Retrieval (RAG):** Indexes badminton technique and drill notes using Sentence-Transformers and ChromaDB to ground feedback in domain references.
4. **LLM Coaching & Drill Generation:** Uses the Google GenAI SDK (`google-genai`) with automatic retry/failover and deterministic fallbacks to produce structured **Pros / Cons / Coaching Suggestions** reports and **AI Practice Drills** session plans.
5. **Multi-Tab Coaching Workspace:** Carries run metrics, reports, and drill plans across **Video Analysis**, **Dashboard**, **Progress**, and **AI Drills** views.

---

## Repository Structure

```text
badminton-video-rag-coach/
├── packages.txt                      # Linux system dependencies for Streamlit Cloud
├── streamlit-app/                    # Main interactive coaching application
│   ├── .streamlit/                   # Streamlit configuration (and local secrets.toml)
│   ├── knowledge_base/               # Badminton coaching & drill reference notes
│   ├── services/                     # Video validator, frame extractor, pose, RAG, LLM services
│   ├── app.py                        # Streamlit entry point & multi-tab UI
│   ├── packages.txt                  # App-level Linux system dependencies
│   ├── requirements.txt              # Python dependencies for Streamlit app
│   └── README.md
└── vercel-flask/                     # Recruiter landing page for Vercel
    ├── api/
    │   └── index.py                  # Flask entry point & /health route
    ├── static/
    │   ├── css/
    │   │   └── style.css             # Landing page styles
    │   └── img/
    │       └── demo/                 # Walkthrough screenshots & pipeline diagram
    ├── templates/
    │   └── index.html                # Landing page template & CTA to Streamlit app
    ├── requirements.txt              # Flask dependency
    └── vercel.json                   # Vercel rewrite rules
