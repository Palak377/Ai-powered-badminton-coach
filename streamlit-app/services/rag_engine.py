from dataclasses import dataclass
from pathlib import Path
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None


@dataclass
class RetrievedNote:
    source: str
    title: str
    content: str
    score: float


class BadmintonRAGEngine:
    def __init__(
        self,
        kb_dir: str | Path | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        base_dir = Path(__file__).resolve().parent.parent
        self.kb_dir = Path(kb_dir) if kb_dir is not None else (base_dir / "knowledge_base")
        self.chunks: list[dict[str, str]] = []
        self._embeddings: np.ndarray | None = None
        self._model = None

        if SentenceTransformer is not None:
            try:
                self._model = SentenceTransformer(model_name)
            except Exception:
                self._model = None

        self._load_notes()
        self._build_embeddings()

    def _load_notes(self) -> None:
        if not self.kb_dir.exists():
            return

        for md_path in sorted(self.kb_dir.rglob("*.md")):
            raw = md_path.read_text(encoding="utf-8").strip()
            if not raw:
                continue
            doc_name = md_path.stem.replace("_", " ").title()
            parts = raw.split("\n## ")
            for i, part in enumerate(parts):
                part = part.strip()
                if not part:
                    continue
                if i > 0:
                    part = "## " + part
                heading = part.splitlines()[0].lstrip("#").strip()
                self.chunks.append(
                    {
                        "source": str(md_path.relative_to(self.kb_dir)),
                        "title": f"{doc_name} - {heading}",
                        "content": part,
                    }
                )

    def _build_embeddings(self) -> None:
        if not self.chunks or self._model is None:
            self._embeddings = None
            return
        texts = [f"{c['title']}\n{c['content']}" for c in self.chunks]
        emb = self._model.encode(texts, normalize_embeddings=True)
        self._embeddings = np.asarray(emb, dtype=np.float32)

    def retrieve(
        self,
        focus_area: str,
        primary_label: str = "",
        primary_angle_deg: float | None = None,
        top_k: int = 3,
    ) -> list[RetrievedNote]:
        if not self.chunks:
            return []

        angle_str = f"{primary_angle_deg:.1f} deg" if primary_angle_deg is not None else "unknown"
        query = (
            f"Badminton focus: {focus_area}. Measured {primary_label}: {angle_str}. "
            f"Technique cues, rules, and corrective drills."
        )

        if self._model is not None and self._embeddings is not None:
            q_vec = np.asarray(self._model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
            scores = self._embeddings @ q_vec
            top_idx = np.argsort(scores)[::-1][:top_k]
            return [
                RetrievedNote(
                    source=self.chunks[int(i)]["source"],
                    title=self.chunks[int(i)]["title"],
                    content=self.chunks[int(i)]["content"],
                    score=round(float(scores[int(i)]), 3),
                )
                for i in top_idx
            ]

        words = {w.lower().strip(".,!?") for w in query.split() if len(w) > 2}
        ranked: list[tuple[float, dict[str, str]]] = []
        for c in self.chunks:
            blob = f"{c['title']} {c['content']}".lower()
            overlap = float(sum(1 for w in words if w in blob))
            ranked.append((overlap, c))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievedNote(source=c["source"], title=c["title"], content=c["content"], score=s)
            for s, c in ranked[:top_k]
        ]