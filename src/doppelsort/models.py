from __future__ import annotations

from dataclasses import dataclass, field

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# DeepFace's published cosine-distance thresholds. A pair is considered a match
# when the cosine distance between embeddings is at or below the model's value.
MODEL_COSINE_DISTANCE_THRESHOLDS: dict[str, float] = {
    "VGG-Face": 0.68,
    "Facenet": 0.40,
    "Facenet512": 0.30,
    "OpenFace": 0.10,
    "DeepFace": 0.23,
    "DeepID": 0.015,
    "ArcFace": 0.68,
    "Dlib": 0.07,
    "SFace": 0.593,
    "GhostFaceNet": 0.65,
}
DEFAULT_MATCH_THRESHOLD = 0.68


@dataclass
class ScanStats:
    indexed: int = 0
    skipped_duplicate: int = 0
    skipped_near_duplicate: int = 0
    no_face: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)

    def __add__(self, other: "ScanStats") -> "ScanStats":
        return ScanStats(
            indexed=self.indexed + other.indexed,
            skipped_duplicate=self.skipped_duplicate + other.skipped_duplicate,
            skipped_near_duplicate=self.skipped_near_duplicate + other.skipped_near_duplicate,
            no_face=self.no_face + other.no_face,
            failed=self.failed + other.failed,
            errors=self.errors + other.errors,
        )
