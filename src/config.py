"""הגדרות כלליות של האפליקציה."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"

# שמות לתצוגה בעברית. מחלקה שלא מופיעה כאן תוצג בשם המקורי שלה
DISPLAY_NAMES = {
    "daisy": "חיננית 🌼",
    "dandelion": "שן הארי 🌾",
    "roses": "ורד 🌹",
    "sunflowers": "חמנייה 🌻",
    "tulips": "צבעוני 🌷",
}

# מתחת לסף הזה החיזוי נחשב "לא בטוח" (אפשר לשנות במסך החיזוי)
DEFAULT_CONFIDENCE_THRESHOLD = 0.60


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label)
