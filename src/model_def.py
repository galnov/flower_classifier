"""הגדרת ארכיטקטורות הרשת. הקובץ משמש גם את האימון וגם את האפליקציה,
כי ב-PyTorch שומרים רק את המשקלים (state_dict) וצריך לבנות את אותה רשת מחדש לפני הטעינה."""
import torch
from torch import nn
from torchvision import models

# ממוצע וסטיית תקן של ערוצי RGB במאגר ImageNet. משמשים לנרמול בזמן האימון ובאפליקציה
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SimpleCNN(nn.Module):
    """רשת קונבולוציה קטנה שנבנית מאפס: 3 בלוקים של Conv → ReLU → MaxPool, ואחריהם שכבות Fully Connected."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # ממוצע על כל מפת מאפיינים → וקטור באורך 128
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),  # פלט: logits. ה-Softmax מופעל בנפרד
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(model_type: str, num_classes: int, dropout: float = 0.3,
                pretrained: bool = False) -> nn.Module:
    """בונה את הרשת לפי הסוג שנבחר.
    model_type="transfer": MobileNetV2 עם שכבת סיווג חדשה; "cnn": רשת SimpleCNN מאפס.
    pretrained=True טוען משקלים שאומנו על ImageNet (רק באימון, האפליקציה טוענת את המשקלים שלנו)."""
    if model_type == "cnn":
        return SimpleCNN(num_classes, dropout)

    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    for p in model.features.parameters():
        p.requires_grad = False  # מקפיאים את חלק חילוץ המאפיינים
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.last_channel, num_classes),  # 1280 → מספר המחלקות
    )
    return model
