"""מסך הזיהוי: קליטת תמונה, הכנתה לחיזוי, הרצת המודל והצגת התוצאה."""
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import DEFAULT_CONFIDENCE_THRESHOLD
from src.history import PredictionHistory
from src.ui import require_model

st.title("🔍 זיהוי פרח")
classifier = require_model()
history = PredictionHistory()

# ---------- קלט ----------
with st.sidebar:
    st.markdown("### הגדרות")
    threshold = st.slider(
        "סף ביטחון", 0.0, 1.0, DEFAULT_CONFIDENCE_THRESHOLD, 0.05,
        help="אם ההסתברות הגבוהה ביותר נמוכה מהסף, החיזוי יסומן כלא בטוח",
    )
    show_details = st.toggle("הצג מה המודל 'רואה'", value=True)

source = st.radio("מקור התמונה", ["📁 העלאת קובץ", "📷 מצלמה"], horizontal=True)
if source.startswith("📁"):
    uploaded = st.file_uploader("בחר תמונה של פרח", type=["jpg", "jpeg", "png", "webp"])
else:
    uploaded = st.camera_input("צלם פרח")

if uploaded is None:
    st.info("העלה תמונה או צלם כדי לקבל חיזוי.", icon="👆")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except (UnidentifiedImageError, OSError):
    st.error("לא הצלחתי לקרוא את הקובץ כתמונה. נסה קובץ JPG או PNG אחר.", icon="🚫")
    st.stop()

# ---------- חיזוי ----------
with st.spinner("המודל חושב..."):
    results = classifier.predict(image)
top = results[0]
uncertain = top.probability < threshold

# שומרים בהיסטוריה רק פעם אחת לכל תמונה, ולא בכל רענון של המסך
image_id = f"{uploaded.name}-{uploaded.size}"
if st.session_state.get("last_image_id") != image_id:
    st.session_state["last_image_id"] = image_id
    history.add(image, top, uncertain)
    st.toast("החיזוי נשמר בהיסטוריה", icon="🕘")

# ---------- פלט ----------
col_img, col_result = st.columns([1, 1], gap="large")
with col_img:
    st.image(ImageOps.exif_transpose(image), caption="התמונה שהתקבלה", width=420)

with col_result:
    st.metric("החיזוי", top.display, f"{top.probability:.1%} ביטחון", delta_color="off", delta_arrow="off")
    if uncertain:
        st.warning(
            f"המודל לא בטוח (פחות מ-{threshold:.0%}). ייתכן שזה לא אחד מ-5 הפרחים שהוא מכיר, "
            "או שהתמונה לא ברורה.",
            icon="🤔",
        )
    else:
        st.success("המודל בטוח בתשובה!", icon="✅")

    st.markdown("**ההסתברות לכל מחלקה:**")
    for r in results:
        st.progress(r.probability, text=f"{r.display}: {r.probability:.1%}")

# ---------- מה המודל רואה ----------
if show_details:
    st.divider()
    st.markdown("#### מה המודל 'רואה'")
    tensor = classifier.preprocess(image)
    c1, c2 = st.columns([1, 2])
    c1.image(classifier.prepare_image(image),
             caption=f"אחרי הקטנה ל-{classifier.img_size[0]}×{classifier.img_size[1]}")
    with c2:
        st.write(
            "לפני החיזוי התמונה עוברת את אותם שלבים שעברו תמונות האימון: תיקון סיבוב, "
            "המרה ל-RGB, הקטנה, חלוקה ב-255, נרמול לפי הממוצע וסטיית התקן של ImageNet, "
            "והעברת ממד הערוצים לפני הגובה והרוחב (פורמט NCHW של PyTorch)."
        )
        st.code(
            f"input shape (N, C, H, W): {tuple(tensor.shape)}\n"
            f"min: {tensor.min().item():.3f}   max: {tensor.max().item():.3f}\n"
            f"original size: {image.size[0]}x{image.size[1]}",
            language=None,
        )
        st.caption("פלט שכבת ה-Softmax, לפי סדר המחלקות של המודל:")
        raw = {r.label: r.probability for r in results}
        st.code("\n".join(f"{name:<12} {raw[name]:.4f}" for name in classifier.class_names), language=None)
