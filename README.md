# 🌸 מזהה הפרחים: פרויקט לדוגמה לסיווג תמונות ב-PyTorch עם פריסה ב-Streamlit

פרויקט מלא מקצה לקצה: אימון רשת נוירונים ב-Google Colab, אפליקציית ווב ב-Python בלבד (Streamlit), ופריסה חינמית ל-Streamlit Community Cloud עם קישור ציבורי קבוע.

## מבנה הפרויקט

```
flower-classifier/
├── streamlit_app.py          ← נקודת הכניסה: הגדרות ותפריט ניווט
├── app_pages/                ← המסכים
│   ├── home.py               ← דף הבית (מסך פתיחה וניווט)
│   ├── classify.py           ← זיהוי פרח: העלאה או מצלמה, חיזוי והסבר
│   ├── about_model.py        ← גרפי אימון, מטריצת בלבול, היפר-פרמטרים
│   └── history.py            ← היסטוריית החיזויים
├── src/                      ← הלוגיקה (המחלקות לתרשים ה-UML)
│   ├── model_def.py          ← הגדרת הרשתות (SimpleCNN, MobileNetV2), משותף לאימון ולאפליקציה
│   ├── classifier.py         ← ImageClassifier, Prediction
│   ├── history.py            ← PredictionHistory, HistoryEntry
│   ├── report.py             ← TrainingReport
│   ├── ui.py                 ← טעינת המודל עם cache, יישור לימין
│   └── config.py             ← שמות בעברית, נתיבים, סף ביטחון
├── model/                    ← כאן שמים את 3 הקבצים שנוצרים באימון
├── training/
│   ├── train_colab.ipynb     ← מחברת האימון ל-Colab
│   └── train.py              ← אותו קוד כסקריפט רגיל
├── requirements.txt          ← הספריות ש-Streamlit Cloud יתקין
└── .streamlit/config.toml    ← צבעי האפליקציה (ערכת נושא)
```

## תרשים מחלקות (UML)

```mermaid
classDiagram
    class Prediction {
        +str label
        +str display
        +float probability
    }
    class SimpleCNN {
        +features Sequential
        +pool AdaptiveAvgPool2d
        +classifier Sequential
        +forward(x) Tensor
    }
    class nn_Module["torch.nn.Module"]
    class ImageClassifier {
        +model nn.Module
        +list class_names
        +tuple img_size
        +ndarray mean
        +ndarray std
        +prepare_image(image) Image
        +preprocess(image) Tensor
        +predict(image) list~Prediction~
    }
    class HistoryEntry {
        +str time
        +Image thumbnail
        +Prediction top
        +bool uncertain
    }
    class PredictionHistory {
        +entries list~HistoryEntry~
        +add(image, top, uncertain)
        +counts_by_class() dict
        +clear()
    }
    class TrainingReport {
        +dict data
        +history_frame(metric) DataFrame
        +confusion_frame() DataFrame
        +per_class_frame() DataFrame
        +hyperparameters_frame() DataFrame
    }
    nn_Module <|-- SimpleCNN
    ImageClassifier --> nn_Module : build_model()
    ImageClassifier ..> Prediction : creates
    PredictionHistory o-- HistoryEntry
    HistoryEntry --> Prediction
```

## תרשים מסכים (Screen flow)

```mermaid
flowchart LR
    Home["🏠 דף הבית"] --> Classify["🔍 זיהוי פרח"]
    Home --> About["📊 על המודל"]
    Home --> History["🕘 היסטוריה"]
    Classify -- "כל חיזוי נשמר" --> History
    History -- "אין עדיין חיזויים" --> Classify
```
התפריט בצד מאפשר לעבור בין כל המסכים בכל רגע.

