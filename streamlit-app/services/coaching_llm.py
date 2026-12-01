import json
import logging
import os
from pathlib import Path
import time
import tomllib
from dataclasses import dataclass

try:
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover
    genai = None
    types = None

logger = logging.getLogger(__name__)


def _resolve_secret_or_env(key: str, default: str = "") -> str:
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val

    if st is not None:
        try:
            sec_val = str(st.secrets.get(key, "")).strip()
            if sec_val:
                return sec_val
        except Exception:
            pass

    secrets_path = Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        try:
            data = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
            file_val = str(data.get(key, "")).strip()
            if file_val:
                return file_val
        except Exception:
            pass

    return default


@dataclass
class CoachingFeedbackReport:
    summary: str
    pros: list[str]
    cons: list[str]
    suggestions: list[str]
    used_llm: bool
    last_error: str = ""


class BadmintonCoachingLLM:
    def __init__(self, api_key: str = "", model: str = ""):
        self.api_key = (api_key or _resolve_secret_or_env("GEMINI_API_KEY")).strip()
        raw_models = (model or _resolve_secret_or_env("GEMINI_MODEL", "gemini-3.8-flash")).strip()
        candidates = [
            m.strip().removeprefix("models/")
            for m in raw_models.split(",")
            if m.strip()
        ]
        self.models = candidates or ["gemini-3.8-flash"]
        self.model = self.models[0]
        self.last_error = ""
        self._client = None

        if self.api_key and genai is not None:
            try:
                self._client = genai.Client(api_key=self.api_key)
            except Exception as exc:
                self.last_error = f"Client init failed: {exc}"
                logger.warning(self.last_error)
                print(f"[BadmintonCoachingLLM] {self.last_error}")
                self._client = None

    def _fallback(
        self,
        focus_area: str,
        metrics: dict,
        notes: list,
        error_reason: str = "",
    ) -> CoachingFeedbackReport:
        label = str(metrics.get("primary_label") or "Primary Joint Angle")
        angle = metrics.get("primary_angle_deg")
        angle_txt = f"{float(angle):.1f}°" if angle is not None else "not clearly detected"
        cons = [
            "Deterministic fallback mode active (no live Gemini API response).",
            f"Measured {label} is {angle_txt}; check consistency across full movement.",
        ]
        if error_reason:
            cons.append(f"Gemini error: {error_reason[:120]}")

        return CoachingFeedbackReport(
            summary=(
                f"Focus: {focus_area}. Measured {label}: {angle_txt} across "
                f"{metrics.get('frames_with_pose', 0)}/{metrics.get('frames_extracted', 0)} pose frames. "
                f"Retrieved {len(notes)} coaching reference note(s)."
            ),
            pros=[
                f"Pipeline extracted frames and evaluated {focus_area}.",
                f"Matched {len(notes)} badminton technique/drill note(s) from knowledge base.",
            ],
            cons=cons[:3],
            suggestions=[
                "Run 3 sets of 15 controlled shadow reps focusing on extension and balance.",
                "Film from a clear angle so racket arm, knees, and footwork stay visible.",
            ],
            used_llm=False,
            last_error=error_reason,
        )

    @staticmethod
    def _is_transient_503(exc: Exception) -> bool:
        msg = str(exc).upper()
        return "503" in msg or "UNAVAILABLE" in msg or "HIGH DEMAND" in msg

    def generate(self, focus_area: str, metrics: dict, notes: list) -> CoachingFeedbackReport:
        self.last_error = ""
        if self._client is None or types is None:
            reason = self.last_error or "Gemini client not initialized or google-genai unavailable."
            return self._fallback(focus_area, metrics, notes, error_reason=reason)

        context_text = "\n\n".join(
            f"[{getattr(n, 'source', 'kb')} - {getattr(n, 'title', 'Note')}]\n{getattr(n, 'content', '')}"
            for n in notes
        ) or "No reference notes retrieved."

        prompt = (
            "You are a concise, practical badminton coach.\n"
            f"Focus area: {focus_area}\n"
            f"Session metrics: {json.dumps(metrics)}\n\n"
            f"Coaching reference notes:\n{context_text}\n\n"
            "Return ONLY valid JSON with keys:\n"
            '- "summary": 2-3 sentence overview\n'
            '- "pros": array of 2-3 short strings\n'
            '- "cons": array of 2-3 short strings\n'
            '- "suggestions": array of 2-3 concrete drill/technique strings'
        )

        last_exc_msg = ""
        for model_name in self.models:
            for attempt in range(2):
                try:
                    resp = self._client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.3,
                        ),
                    )
                    parsed = json.loads((resp.text or "").strip())
                    self.model = model_name
                    return CoachingFeedbackReport(
                        summary=str(parsed.get("summary", "")).strip(),
                        pros=[str(x).strip() for x in parsed.get("pros", []) if str(x).strip()][:3],
                        cons=[str(x).strip() for x in parsed.get("cons", []) if str(x).strip()][:3],
                        suggestions=[str(x).strip() for x in parsed.get("suggestions", []) if str(x).strip()][:3],
                        used_llm=True,
                        last_error="",
                    )
                except Exception as exc:
                    err_msg = f"{model_name} -> {type(exc).__name__}: {exc}"
                    last_exc_msg = err_msg
                    logger.warning("Gemini generate_content failed: %s", err_msg)
                    print(f"[BadmintonCoachingLLM] {err_msg}")
                    if attempt == 0 and self._is_transient_503(exc):
                        time.sleep(1.5)
                        continue
                    break

        self.last_error = last_exc_msg
        return self._fallback(focus_area, metrics, notes, error_reason=last_exc_msg)