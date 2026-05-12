from dataclasses import dataclass
from datetime import datetime
from typing import Any

from faster_whisper import WhisperModel

from src.config import (
    AUDIO_FILE,
    TRANSCRIPT_JSON,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL,
)
from src.utils.io_helpers import write_json


@dataclass
class WordItem:
    word: str
    start: float
    end: float
    probability: float


def transcribe_audio(audio_path=AUDIO_FILE) -> dict[str, Any]:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = WhisperModel(
        WHISPER_MODEL,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )

    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
    )

    transcript_parts: list[str] = []
    words: list[dict[str, Any]] = []

    for seg in segments:
        transcript_parts.append(seg.text.strip())
        for w in seg.words or []:
            item = WordItem(
                word=w.word,
                start=round(w.start, 3),
                end=round(w.end, 3),
                probability=round(w.probability, 4),
            )
            words.append(item.__dict__)

    payload = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "audio_file": str(audio_path),
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "transcript": " ".join([x for x in transcript_parts if x]).strip(),
        "words": words,
    }
    return payload


def run() -> None:
    result = transcribe_audio()
    write_json(TRANSCRIPT_JSON, result)
    print(f"Saved transcript to: {TRANSCRIPT_JSON}")


if __name__ == "__main__":
    run()
