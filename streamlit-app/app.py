import os
import tempfile
import uuid
from pathlib import Path
import numpy as np
import streamlit as st
from dotenv import load_dotenv

from services.coaching_llm import BadmintonCoachingLLM
from services.frame_extractor import extract_frames_and_keyframe
from services.pose_analyzer import BadmintonPoseAnalyzer
from services.rag_engine import BadmintonRAGEngine
from services.video_validator import validate_badminton_video

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
STORAGE_RUNS_DIR = APP_DIR / "storage" / "runs"


def get_gemini_api_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


st.set_page_config(
    page_title="Badminton Video-RAG Coach",
    page_icon="🏸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
        height: 3.2rem !important;
    }
    .stApp {
        background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 220px) !important;
        color: #0f172a !important;
    }
    .block-container {
        padding-top: 4.2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1240px !important;
    }
    .brand-box {
        background: linear-gradient(135deg, #0f766e 0%, #0284c7 100%);
        color: #ffffff;
        padding: 10px 16px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.05rem;
        white-space: nowrap;
    }
    .hero-card {
        background: #ffffff;
        border: 1px solid #ccfbf1;
        border-left: 5px solid #0f766e;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .stage-box {
        border-radius: 12px;
        padding: 12px;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
        text-align: center;
    }
    .stage-running {
        background: #eff6ff;
        border-color: #3b82f6;
        color: #1d4ed8;
    }
    .stage-done {
        background: #ecfdf5;
        border-color: #10b981;
        color: #065f46;
    }
    .panel-card {
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
    }
    .pro-panel {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        color: #14532d;
    }
    .con-panel {
        background: #fef2f2;
        border: 1px solid #fecaca;
        color: #7f1d1d;
    }
    .sug-panel {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e3a8a;
    }

    /* Push Run Coaching Pipeline button slightly lower */
    div.stButton > button {
        margin-top: 0.75rem !important;
    }

    /* Make Focus Area selectbox and dropdown popup solid opaque white */
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span {
        background-color: #ffffff !important;
        color: #0f172a !important;
        opacity: 1 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        opacity: 1 !important;
        backdrop-filter: none !important;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16) !important;
    }
    li[role="option"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        opacity: 1 !important;
    }
    li[role="option"]:hover {
        background-color: #ecfdf5 !important;
        color: #0f766e !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "active_page" not in st.session_state:
    st.session_state.active_page = "Video Analysis"
if "run_history" not in st.session_state:
    st.session_state.run_history = []

STAGES = [
    "1. Video Validation",
    "2. Frame Extraction",
    "3. Pose & Angles",
    "4. RAG Retrieval",
    "5. AI Feedback",
]

NAV_ITEMS = ["Video Analysis", "Dashboard", "Progress", "AI Drills", "Settings"]


def render_navbar() -> str:
    api_ready = bool(get_gemini_api_key())
    brand_col, n1, n2, n3, n4, n5, status_col = st.columns([2.2, 1.35, 1.15, 1.0, 1.0, 1.0, 1.3])

    with brand_col:
        st.markdown('<div class="brand-box">🏸 Badminton Coach</div>', unsafe_allow_html=True)

    for col, name in zip([n1, n2, n3, n4, n5], NAV_ITEMS):
        with col:
            btn_type = "primary" if st.session_state.active_page == name else "secondary"
            if st.button(name, key=f"nav_{name}", type=btn_type, use_container_width=True):
                st.session_state.active_page = name
                st.rerun()

    with status_col:
        st.markdown(
            f"<div style='text-align:right;padding-top:8px;font-weight:600;color:#0f766e;white-space:nowrap;'>"
            f"{'Gemini Ready' if api_ready else 'Stub Mode'}</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    return st.session_state.active_page


def render_stages(statuses: dict[str, str]) -> None:
    cols = st.columns(len(STAGES))
    for col, name in zip(cols, STAGES):
        state = statuses.get(name, "pending")
        cls = "stage-box"
        badge = "⏳ Pending"
        if state == "running":
            cls += " stage-running"
            badge = "🔄 Running"
        elif state == "done":
            cls += " stage-done"
            badge = "✅ Done"
        col.markdown(
            f'<div class="{cls}"><div style="font-weight:700;font-size:0.85rem;">{name}</div>'
            f'<div style="font-size:0.8rem;margin-top:4px;">{badge}</div></div>',
            unsafe_allow_html=True,
        )


def fmt_deg(val: float | None) -> str:
    return f"{val:.1f}°" if val is not None else "N/A"


page = render_navbar()
history = st.session_state.run_history

if page == "Dashboard":
    st.header("Coaching Dashboard")
    if not history:
        st.info("No runs recorded yet. Analyze a clip on **Video Analysis** first.")
        st.stop()

    latest = history[-1]
    angles = [r["primary_angle_deg"] for r in history if r["primary_angle_deg"] is not None]
    avg_angle = f"{np.mean(angles):.1f}°" if angles else "N/A"

    c1, c2, c3 = st.columns(3)
    c1.metric("Runs Completed", str(len(history)))
    c2.metric("Average Primary Angle", avg_angle)
    c3.metric("Latest Focus Area", latest["focus_area"])

    st.subheader("Run History")
    for idx, item in enumerate(reversed(history), start=1):
        st.markdown(
            f"**{idx}. {item['clip_name']}** — *{item['focus_area']}* | "
            f"{item['primary_label']}: **{fmt_deg(item['primary_angle_deg'])}**"
        )
        st.caption(item["summary"])
    st.stop()

if page == "Progress":
    st.header("Progress Over Runs")
    if not history:
        st.info("Run at least one video clip to track joint angles across sessions.")
        st.stop()

    chart_rows = [
        {"Run": i + 1, "Primary Angle (deg)": r["primary_angle_deg"]}
        for i, r in enumerate(history)
        if r["primary_angle_deg"] is not None
    ]
    if chart_rows:
        st.line_chart(chart_rows, x="Run", y="Primary Angle (deg)")
    else:
        st.warning("No joint angle measurements recorded yet.")
    st.stop()

if page == "AI Drills":
    st.header("AI Practice Drills")
    drill_focus = st.selectbox(
        "Target Focus Area",
        ["Overhead Clear / Smash", "Net Lunge & Recovery", "Split-Step Footwork", "Backhand Stroke"],
        key="ai_drills_focus",
    )
    if st.button("Generate Drill Plan", type="primary"):
        latest_angle = history[-1]["primary_angle_deg"] if history else None
        latest_label = history[-1]["primary_label"] if history else "Primary Angle"
        rag = BadmintonRAGEngine(kb_dir=APP_DIR / "knowledge_base")
        notes = rag.retrieve(drill_focus, latest_label, latest_angle, top_k=2)
        llm = BadmintonCoachingLLM(api_key=get_gemini_api_key())
        plan = llm.generate(
            drill_focus,
            {"focus_area": drill_focus, "primary_label": latest_label, "primary_angle_deg": latest_angle},
            notes,
        )
        st.subheader("Session Plan")
        st.write(plan.summary)
        for s in plan.suggestions:
            st.markdown(f"- {s}")
    st.stop()

if page == "Settings":
    st.header("Settings & Environment")
    st.write(f"**API Status:** {'Configured (Gemini)' if get_gemini_api_key() else 'Stub Mode (no key found)'}")
    st.write(f"**Runs Storage Path:** `{STORAGE_RUNS_DIR}`")
    if st.button("Clear Session Run History"):
        st.session_state.run_history = []
        st.success("Cleared session run history.")
    st.stop()

# --- Video Analysis Page ---
st.markdown(
    """
    <div class="hero-card">
        <h2 style="margin:0 0 6px 0;">AI-Powered Video-RAG Badminton Coach</h2>
        <p style="margin:0;color:#475569;">Upload a practice clip to run validation, frame extraction, MediaPipe pose angles, RAG retrieval, and coaching feedback.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([2, 1])
with left_col:
    uploaded = st.file_uploader("Upload badminton clip (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"])
with right_col:
    focus_area = st.selectbox(
        "Focus Area",
        ["Overhead Clear / Smash", "Net Lunge & Recovery", "Split-Step Footwork", "Backhand Stroke"],
    )

stage_status = {s: "pending" for s in STAGES}
stage_placeholder = st.empty()
with stage_placeholder.container():
    render_stages(stage_status)

if uploaded is not None and st.button("Run Coaching Pipeline", type="primary"):
    run_id = uuid.uuid4().hex[:8]
    run_dir = STORAGE_RUNS_DIR / run_id

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix or ".mp4") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_video = Path(tmp.name)

    try:
        # Stage 1: Video Validation
        stage_status["1. Video Validation"] = "running"
        with stage_placeholder.container():
            render_stages(stage_status)
        val = validate_badminton_video(tmp_video)
        stage_status["1. Video Validation"] = "done"

        if not val.is_valid:
            with stage_placeholder.container():
                render_stages(stage_status)
            st.error(val.message)
            st.stop()

        # Stage 2: Frame Extraction
        stage_status["2. Frame Extraction"] = "running"
        with stage_placeholder.container():
            render_stages(stage_status)
        frames, keyframe = extract_frames_and_keyframe(tmp_video, num_frames=6, save_dir=run_dir)
        stage_status["2. Frame Extraction"] = "done"

        # Stage 3: Pose & Angles
        stage_status["3. Pose & Angles"] = "running"
        with stage_placeholder.container():
            render_stages(stage_status)
        analyzer = BadmintonPoseAnalyzer()
        try:
            pose_frames = analyzer.analyze_frames(frames, focus_area=focus_area)
        finally:
            analyzer.close()
        detected = [p for p in pose_frames if p.pose_detected]
        hero_pose = max(
            detected,
            key=lambda p: p.primary_angle_deg if p.primary_angle_deg is not None else -1.0,
            default=pose_frames[len(pose_frames) // 2] if pose_frames else None,
        )
        stage_status["3. Pose & Angles"] = "done"

        # Stage 4: RAG Retrieval
        stage_status["4. RAG Retrieval"] = "running"
        with stage_placeholder.container():
            render_stages(stage_status)
        rag = BadmintonRAGEngine(kb_dir=APP_DIR / "knowledge_base")
        notes = rag.retrieve(
            focus_area=focus_area,
            primary_label=hero_pose.primary_label if hero_pose else "",
            primary_angle_deg=hero_pose.primary_angle_deg if hero_pose else None,
            top_k=3,
        )
        stage_status["4. RAG Retrieval"] = "done"

        # Stage 5: AI Feedback
        stage_status["5. AI Feedback"] = "running"
        with stage_placeholder.container():
            render_stages(stage_status)
        metrics_payload = {
            "run_id": run_id,
            "focus_area": focus_area,
            "duration_sec": val.duration_sec,
            "frames_extracted": len(frames),
            "frames_with_pose": len(detected),
            "keyframe_sec": keyframe.timestamp_sec if keyframe else None,
            "primary_label": hero_pose.primary_label if hero_pose else None,
            "primary_angle_deg": hero_pose.primary_angle_deg if hero_pose else None,
            "right_elbow_deg": hero_pose.right_elbow_deg if hero_pose else None,
            "left_elbow_deg": hero_pose.left_elbow_deg if hero_pose else None,
            "right_knee_deg": hero_pose.right_knee_deg if hero_pose else None,
            "left_knee_deg": hero_pose.left_knee_deg if hero_pose else None,
        }
        llm = BadmintonCoachingLLM(api_key=get_gemini_api_key())
        report = llm.generate(focus_area=focus_area, metrics=metrics_payload, notes=notes)
        stage_status["5. AI Feedback"] = "done"

        with stage_placeholder.container():
            render_stages(stage_status)

        st.session_state.run_history.append(
            {
                "run_id": run_id,
                "clip_name": uploaded.name,
                "focus_area": focus_area,
                "primary_label": hero_pose.primary_label if hero_pose else "N/A",
                "primary_angle_deg": hero_pose.primary_angle_deg if hero_pose else None,
                "frames_with_pose": len(detected),
                "total_frames": len(frames),
                "summary": report.summary,
                "suggestions": report.suggestions,
            }
        )

        st.subheader("Key Frame & Joint Angles")
        img_col, stat_col = st.columns([1.2, 1])
        with img_col:
            if hero_pose is not None:
                st.image(
                    hero_pose.annotated_rgb,
                    caption=f"Run {run_id} • {hero_pose.timestamp_sec}s • {hero_pose.primary_label}",
                    use_container_width=True,
                )
        with stat_col:
            st.metric(
                hero_pose.primary_label if hero_pose else "Primary Angle",
                fmt_deg(hero_pose.primary_angle_deg) if hero_pose else "N/A",
                delta=f"{len(detected)}/{len(pose_frames)} pose frames",
            )
            m1, m2 = st.columns(2)
            m1.metric("Right Elbow", fmt_deg(hero_pose.right_elbow_deg) if hero_pose else "N/A")
            m2.metric("Left Elbow", fmt_deg(hero_pose.left_elbow_deg) if hero_pose else "N/A")
            m3, m4 = st.columns(2)
            m3.metric("Right Knee", fmt_deg(hero_pose.right_knee_deg) if hero_pose else "N/A")
            m4.metric("Left Knee", fmt_deg(hero_pose.left_knee_deg) if hero_pose else "N/A")

        st.subheader("Coaching Report")
        st.write(report.summary)

        p_col, c_col, s_col = st.columns(3)
        p_col.markdown(
            f'<div class="panel-card pro-panel"><strong>Pros</strong><br>{"<br>".join("• " + x for x in report.pros)}</div>',
            unsafe_allow_html=True,
        )
        c_col.markdown(
            f'<div class="panel-card con-panel"><strong>Cons</strong><br>{"<br>".join("• " + x for x in report.cons)}</div>',
            unsafe_allow_html=True,
        )
        s_col.markdown(
            f'<div class="panel-card sug-panel"><strong>Coaching Suggestions</strong><br>{"<br>".join("• " + x for x in report.suggestions)}</div>',
            unsafe_allow_html=True,
        )

        if pose_frames:
            st.subheader("Frame Strip")
            f_cols = st.columns(len(pose_frames))
            for col, pf in zip(f_cols, pose_frames):
                col.image(
                    pf.annotated_rgb,
                    caption=f"{pf.timestamp_sec}s ({fmt_deg(pf.primary_angle_deg)})",
                    use_container_width=True,
                )
    finally:
        if tmp_video.exists():
            tmp_video.unlink(missing_ok=True)