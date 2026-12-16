"""פונקציות עזר שמשותפות לכל המסכים."""
import streamlit as st

from src.classifier import ImageClassifier
from src.config import MODEL_DIR
from src.report import TrainingReport


def set_rtl() -> None:
    """מיישרת את כל האפליקציה לימין (עברית). זו שורת העיצוב היחידה בפרויקט ואפשר להעתיק אותה כמו שהיא."""
    st.markdown(
        "<style>"
        ".stApp, [data-testid='stSidebar'] {direction: rtl; text-align: right;}"
        "h1, h2, h3, h4 {text-align: right !important;}"
        "[data-testid='stVegaLiteChart'], [data-testid='stCode'] {direction: ltr; text-align: left;}"
        "</style>",
        unsafe_allow_html=True,
    )


def model_files_exist() -> bool:
    return all((MODEL_DIR / name).exists() for name in ("model.pt", "labels.json", "training_report.json"))


@st.cache_resource(show_spinner="טוען את המודל...")
def load_classifier() -> ImageClassifier:
    """המודל נטען פעם אחת בלבד ומשותף לכל המשתמשים (cache_resource)."""
    return ImageClassifier(MODEL_DIR)


@st.cache_data
def load_report() -> TrainingReport | None:
    path = MODEL_DIR / "training_report.json"
    return TrainingReport(path) if path.exists() else None


def require_model() -> ImageClassifier:
    """מחזירה את המודל, או עוצרת את המסך עם הודעת שגיאה אם קבצי המודל חסרים."""
    if not model_files_exist():
        st.error(
            "קבצי המודל לא נמצאו. צריך להריץ את מחברת האימון ולהעתיק את "
            "`model.pt`, `labels.json` ו-`training_report.json` לתיקייה `model/`.",
            icon="🚫",
        )
        st.stop()
    return load_classifier()
