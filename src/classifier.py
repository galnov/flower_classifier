"""המחלקה שעוטפת את המודל המאומן: טעינה, הכנת תמונה (preprocess) וחיזוי."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import display_name
from src.model_def import build_model


@dataclass
class Prediction:
    """תוצאת חיזוי עבור מחלקה אחת."""
    label: str          # שם המחלקה כפי שהמודל מכיר אותה (למשל "roses")
    display: str        # שם לתצוגה בעברית (למשל "ורד 🌹")
    probability: float  # הסתברות בין 0 ל-1


class ImageClassifier:
    """בונה את הרשת, טוען לתוכה את המשקלים מהתיקייה model/ ומבצע חיזוי על תמונה אחת."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        with open(model_dir / "labels.json", encoding="utf-8") as f:
            self.class_names: list[str] = json.load(f)
        with open(model_dir / "training_report.json", encoding="utf-8") as f:
            report = json.load(f)

        # פרטי הנרמול וסוג הרשת נקראים מהדוח, כדי שיהיו זהים בדיוק לאלה שבאימון
        prep = report["preprocessing"]
        self.img_size: tuple[int, int] = (prep["img_size"], prep["img_size"])
        self.mean = np.array(prep["mean"], dtype=np.float32)
        self.std = np.array(prep["std"], dtype=np.float32)

        hp = report["hyperparameters"]
        self.model = build_model(hp["model_type"], len(self.class_names), hp["dropout"], pretrained=False)
        state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()  # מצב חיזוי: מכבה Dropout ומקבע את BatchNorm

    def prepare_image(self, image: Image.Image) -> Image.Image:
        """מתקנת סיבוב לפי EXIF (תמונות מטלפון), ממירה ל-RGB ומקטינה לגודל שהמודל מצפה לו."""
        image = ImageOps.exif_transpose(image).convert("RGB")
        return image.resize(self.img_size, Image.Resampling.BILINEAR)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """ממירה תמונה לטנזור שהמודל יכול לקבל: צורה (1, 3, H, W), מנורמל כמו באימון."""
        array = np.asarray(self.prepare_image(image), dtype=np.float32) / 255.0  # (H, W, 3) בטווח [0, 1]
        array = (array - self.mean) / self.std                                   # נרמול לפי ערוץ
        array = array.transpose(2, 0, 1)                                         # (3, H, W): ערוצים קודם
        return torch.from_numpy(array).unsqueeze(0)                              # הוספת ממד ה-batch

    def predict(self, image: Image.Image) -> list[Prediction]:
        """מחזירה את כל המחלקות ממוינות מההסתברות הגבוהה לנמוכה."""
        with torch.inference_mode():
            logits = self.model(self.preprocess(image))
            probabilities = torch.softmax(logits, dim=1)[0].tolist()
        results = [
            Prediction(label=name, display=display_name(name), probability=p)
            for name, p in zip(self.class_names, probabilities)
        ]
        return sorted(results, key=lambda r: r.probability, reverse=True)
