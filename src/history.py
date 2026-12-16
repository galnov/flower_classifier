"""שמירת היסטוריית החיזויים של המשתמש לאורך הביקור באתר (בזיכרון של ה-session)."""
from dataclasses import dataclass
from datetime import datetime

import streamlit as st
from PIL import Image

from src.classifier import Prediction


@dataclass
class HistoryEntry:
    time: str
    thumbnail: Image.Image
    top: Prediction
    uncertain: bool


class PredictionHistory:
    """רשימת החיזויים נשמרת ב-st.session_state, כך שהיא נשארת בזמן מעבר בין מסכים."""

    KEY = "prediction_history"

    def __init__(self):
        if self.KEY not in st.session_state:
            st.session_state[self.KEY] = []

    @property
    def entries(self) -> list[HistoryEntry]:
        return st.session_state[self.KEY]

    def add(self, image: Image.Image, top: Prediction, uncertain: bool) -> None:
        thumb = image.copy()
        thumb.thumbnail((200, 200))
        self.entries.insert(0, HistoryEntry(datetime.now().strftime("%H:%M:%S"), thumb, top, uncertain))

    def counts_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self.entries:
            counts[e.top.display] = counts.get(e.top.display, 0) + 1
        return counts

    def clear(self) -> None:
        st.session_state[self.KEY] = []

    def __len__(self) -> int:
        return len(self.entries)
