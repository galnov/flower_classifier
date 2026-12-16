"""קריאת דוח האימון (training_report.json) והמרתו לטבלאות שנוח להציג."""
import json
from pathlib import Path

import pandas as pd

from src.config import display_name


class TrainingReport:
    def __init__(self, report_path: str | Path):
        with open(report_path, encoding="utf-8") as f:
            self.data: dict = json.load(f)
        self.class_names: list[str] = self.data["class_names"]

    @property
    def display_names(self) -> list[str]:
        return [display_name(c) for c in self.class_names]

    def history_frame(self, metric: str) -> pd.DataFrame:
        """טבלה עם עמודות 'אימון' ו'בדיקה' לכל epoch, עבור loss או accuracy."""
        h = self.data["history"]
        df = pd.DataFrame({"אימון": h[metric], "בדיקה": h[f"val_{metric}"]})
        df.index = range(1, len(df) + 1)
        df.index.name = "epoch"
        return df

    def confusion_frame(self) -> pd.DataFrame:
        names = self.display_names
        return pd.DataFrame(
            self.data["confusion_matrix"],
            index=pd.Index(names, name="מחלקה אמיתית"),
            columns=pd.Index(names, name="חיזוי"),
        )

    def per_class_frame(self) -> pd.DataFrame:
        rows = [
            {"מחלקה": display_name(c), "Precision": v["precision"], "Recall": v["recall"],
             "תמונות במאגר": self.data["dataset"]["class_counts"].get(c, 0)}
            for c, v in self.data["per_class"].items()
        ]
        return pd.DataFrame(rows).set_index("מחלקה")

    def hyperparameters_frame(self) -> pd.DataFrame:
        hp = self.data["hyperparameters"]
        return pd.DataFrame({"ערך": [str(v) for v in hp.values()]}, index=pd.Index(hp.keys(), name="פרמטר"))
