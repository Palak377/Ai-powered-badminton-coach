import os
from pathlib import Path
from flask import Flask, jsonify, render_template

BASE_DIR = Path(__file__).resolve().parent.parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)


@app.get("/")
def home():
    streamlit_url = os.getenv(
        "STREAMLIT_APP_URL",
        "https://ai-powered-bappton-coach-5hza7xk5aceofhuvdh7zsa.streamlit.app/",
    ).strip()
    return render_template("index.html", streamlit_url=streamlit_url)


@app.get("/health")
def health():
    return jsonify({"status": "ok"}), 200