# %% [markdown]
# # אימון מודל לסיווג פרחים (PyTorch)
# המחברת מאמנת רשת נוירונים שמזהה 5 סוגי פרחים, ושומרת את כל מה שהאפליקציה צריכה בתיקייה `model/`:
# - `model.pt`: משקלי המודל המאומן (state_dict)
# - `labels.json`: שמות המחלקות לפי הסדר שבו המודל מחזיר אותן
# - `training_report.json`: היסטוריית האימון, מטריצת בלבול, היפר-פרמטרים ופרטי הנרמול
#
# **ב-Colab:** קודם בוחרים Runtime → Change runtime type → T4 GPU, ואז מריצים את כל התאים (Runtime → Run all).
# האימון לוקח כמה דקות, ובסוף מתקבל להורדה הקובץ `model.zip`.

# %%
import copy
import json
import os
import pathlib
import tarfile
import time
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| torchvision:", torchvision.__version__)
print("מריצים על:", DEVICE, "" if DEVICE.type == "cuda" else "(בלי GPU האימון יהיה איטי יותר)")

# %% [markdown]
# ## 1. היפר-פרמטרים
# כל ההגדרות שאפשר לשנות מרוכזות כאן, וכולן נשמרות בדוח האימון (דרישה בתיק הפרויקט).
#
# `model_type`:
# - `"transfer"`: למידת העברה על MobileNetV2 שאומנה מראש על ImageNet. דיוק גבוה ואימון מהיר.
# - `"cnn"`: רשת קונבולוציה קטנה שנבנית מאפס, כמו זו שלמדו בכיתה. הדיוק נמוך יותר.

# %%
HPARAMS = {
    "model_type": os.environ.get("MODEL_TYPE", "transfer"),  # "transfer" או "cnn"
    "img_size": 224,
    "batch_size": 32,
    "epochs": int(os.environ.get("EPOCHS", 15)),
    "learning_rate": 1e-3,
    "dropout": 0.3,
    "validation_split": 0.2,
    "seed": 42,
    "early_stopping_patience": 4,
}
# בבדיקה מקומית בלי אינטרנט אפשר לבטל את טעינת המשקלים המאומנים מראש
PRETRAINED = not os.environ.get("NO_PRETRAINED")

DATA_DIR = os.environ.get("DATA_DIR")  # תיקייה עם תת-תיקייה לכל מחלקה. אם ריק, מורידים את מאגר הפרחים
OUT_DIR = pathlib.Path(os.environ.get("OUT_DIR", "model"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
torch.manual_seed(HPARAMS["seed"])

# %% [model_def]
# בהרצה מקומית מייבאים את הגדרת הרשת מ-src/model_def.py. במחברת התא הזה מוחלף בקוד עצמו
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.model_def import IMAGENET_MEAN, IMAGENET_STD, build_model

# %% [markdown]
# ## 2. איסוף הנתונים
# מאגר **tf_flowers** כולל כ-3,670 תמונות צבע בגדלים שונים, מחולקות ל-5 תיקיות לפי סוג הפרח.
#
# כדי לאמן על מאגר אחר מגדירים `DATA_DIR` לתיקייה במבנה `DATA_DIR/<שם_מחלקה>/*.jpg`. שאר הקוד נשאר כמו שהוא.

# %%
if DATA_DIR:
    data_dir = pathlib.Path(DATA_DIR)
else:
    data_dir = pathlib.Path("flower_photos")
    if not data_dir.exists():
        url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
        print("מוריד את המאגר...")
        urllib.request.urlretrieve(url, "flower_photos.tgz")
        with tarfile.open("flower_photos.tgz") as tar:
            tar.extractall(".", filter="data")

class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
counts = {p.name: len(list(p.glob("*"))) for p in class_dirs}
print("מספר תמונות בכל מחלקה:", counts, "| סה\"כ:", sum(counts.values()))

# %% [markdown]
# ## 3. הכנת הנתונים ונרמול
# - כל תמונה מוקטנת ל-224×224 פיקסלים.
# - 80% מהתמונות משמשות לאימון ו-20% לבדיקה (validation).
# - **נרמול:** `ToTensor` מחלק ב-255 (טווח [0, 1]), ואחר כך `Normalize` מחסר מכל ערוץ את הממוצע ומחלק בסטיית התקן של ImageNet:
#   `(x/255 - mean) / std`. האפליקציה מבצעת **בדיוק** את אותו נרמול לפני החיזוי.
# - **Data Augmentation** (היפוך, סיבוב ושינויי צבע אקראיים) מופעל רק על נתוני האימון, כדי להתמודד עם התאמת יתר.

# %%
IMG = (HPARAMS["img_size"], HPARAMS["img_size"])
normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
train_tf = transforms.Compose([
    transforms.Resize(IMG),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    normalize,
])
val_tf = transforms.Compose([transforms.Resize(IMG), transforms.ToTensor(), normalize])

# שתי "תצוגות" של אותה תיקייה: אחת עם augmentation ואחת בלעדיו, ומחלקים ביניהן את האינדקסים
train_full = datasets.ImageFolder(data_dir, transform=train_tf)
val_full = datasets.ImageFolder(data_dir, transform=val_tf)
class_names = train_full.classes
NUM_CLASSES = len(class_names)

perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(HPARAMS["seed"])).tolist()
n_val = int(len(perm) * HPARAMS["validation_split"])
train_ds = Subset(train_full, perm[n_val:])
val_ds = Subset(val_full, perm[:n_val])

loader_args = dict(batch_size=HPARAMS["batch_size"], num_workers=2, pin_memory=DEVICE.type == "cuda")
train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
print(f"מחלקות: {class_names} | אימון: {len(train_ds)} | בדיקה: {len(val_ds)}")

# %% [markdown]
# ## 4. בניית המודל
# פונקציית השגיאה: **Cross-Entropy**. היא מקבלת logits ומפעילה Softmax בעצמה.
# האופטימייזר: **Adam**, ירידה במורד הגרדיאנט עם קצב למידה מסתגל. הוא מעדכן רק את הפרמטרים שלא הוקפאו.

# %%
model = build_model(HPARAMS["model_type"], NUM_CLASSES, HPARAMS["dropout"], pretrained=PRETRAINED).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    (p for p in model.parameters() if p.requires_grad), lr=HPARAMS["learning_rate"]
)
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model.__class__.__name__, f"| פרמטרים: {total_params:,} | נלמדים: {trainable_params:,}")

# %% [markdown]
# ## 5. לולאת האימון
# בכל batch מתבצעים ארבעת השלבים שלמדנו:
# 1. **חלחול קדימה** (forward): `outputs = model(images)`
# 2. **חישוב השגיאה**: `loss = criterion(outputs, labels)`
# 3. **חלחול לאחור** (backpropagation): `loss.backward()` מחשב את הגרדיאנטים
# 4. **עדכון הפרמטרים**: `optimizer.step()`
#
# **Early stopping:** אם ה-loss על נתוני הבדיקה לא משתפר כמה epochs ברצף, עוצרים וחוזרים למשקלים הטובים ביותר.

# %%
def run_epoch(loader, train: bool):
    """מריץ epoch אחד ומחזיר (loss ממוצע, דיוק)."""
    model.train(train)
    if train and HPARAMS["model_type"] == "transfer":
        model.features.eval()  # שכבות ה-BatchNorm של החלק המוקפא נשארות קבועות
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)              # 1. חלחול קדימה
            loss = criterion(outputs, labels)    # 2. חישוב השגיאה
            if train:
                optimizer.zero_grad()
                loss.backward()                  # 3. חלחול לאחור
                optimizer.step()                 # 4. עדכון הפרמטרים
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
best_loss, best_state, bad_epochs = float("inf"), None, 0
t0 = time.time()
for epoch in range(1, HPARAMS["epochs"] + 1):
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    va_loss, va_acc = run_epoch(val_loader, train=False)
    for k, v in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
        history[k].append(round(v, 4))
    print(f"Epoch {epoch:2d} | loss {tr_loss:.4f} acc {tr_acc:.1%} | val_loss {va_loss:.4f} val_acc {va_acc:.1%}")

    if va_loss < best_loss:
        best_loss, best_state, bad_epochs = va_loss, copy.deepcopy(model.state_dict()), 0
    else:
        bad_epochs += 1
        if bad_epochs >= HPARAMS["early_stopping_patience"]:
            print("Early stopping: ה-loss על נתוני הבדיקה הפסיק להשתפר")
            break
model.load_state_dict(best_state)
train_seconds = round(time.time() - t0, 1)
print(f"זמן אימון: {train_seconds} שניות")

# %% [markdown]
# ## 6. הערכת ביצועים: מטריצת בלבול ודיוק לכל מחלקה

# %%
model.eval()
y_true, y_pred = [], []
with torch.inference_mode():
    for images, labels in val_loader:
        preds = model(images.to(DEVICE)).argmax(dim=1).cpu()
        y_true.extend(labels.tolist())
        y_pred.extend(preds.tolist())
y_true, y_pred = np.array(y_true), np.array(y_pred)

confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
for t, p in zip(y_true, y_pred):
    confusion[t, p] += 1

per_class = {}
for i, name in enumerate(class_names):
    tp = confusion[i, i]
    precision = tp / confusion[:, i].sum() if confusion[:, i].sum() else 0.0
    recall = tp / confusion[i, :].sum() if confusion[i, :].sum() else 0.0
    per_class[name] = {"precision": round(float(precision), 3), "recall": round(float(recall), 3)}

val_accuracy = float((y_true == y_pred).mean())
print(f"דיוק על נתוני הבדיקה: {val_accuracy:.1%}")
print(confusion)

# %% [markdown]
# ## 7. שמירת המודל והדוח
# ב-PyTorch שומרים רק את **המשקלים** (`state_dict`). האפליקציה בונה את אותה ארכיטקטורה מ-`src/model_def.py`
# וטוענת לתוכה את המשקלים, לכן סוג המודל וגודל הקלט נשמרים בדוח.

# %%
torch.save(model.state_dict(), OUT_DIR / "model.pt")
with open(OUT_DIR / "labels.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

report = {
    "created": time.strftime("%Y-%m-%d %H:%M"),
    "framework": f"PyTorch {torch.__version__} · torchvision {torchvision.__version__}",
    "hyperparameters": HPARAMS,
    "preprocessing": {
        "img_size": HPARAMS["img_size"],
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "normalization": "(x/255 - mean) / std",
    },
    "dataset": {"class_counts": counts, "train_samples": len(train_ds), "val_samples": len(val_ds)},
    "model": {"name": model.__class__.__name__, "type": HPARAMS["model_type"],
              "total_params": total_params, "trainable_params": trainable_params},
    "history": history,
    "epochs_run": len(history["loss"]),
    "train_seconds": train_seconds,
    "val_accuracy": round(val_accuracy, 4),
    "confusion_matrix": confusion.tolist(),
    "per_class": per_class,
    "class_names": class_names,
}
with open(OUT_DIR / "training_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("נשמר:", sorted(p.name for p in OUT_DIR.iterdir()))

# %% [markdown]
# ## 8. הורדת התוצאות (ב-Colab)
# מורידים את `model.zip`, פותחים אותו ומעתיקים את שלושת הקבצים לתיקייה `model/` בפרויקט של האפליקציה.

# %%
try:
    from google.colab import files  # קיים רק ב-Colab
    import shutil
    shutil.make_archive("model", "zip", OUT_DIR)
    files.download("model.zip")
except ImportError:
    print("לא ב-Colab: הקבצים נמצאים בתיקייה", OUT_DIR.resolve())
