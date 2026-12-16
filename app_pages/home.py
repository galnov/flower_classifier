"""מסך הפתיחה: הסבר על הפרויקט וניווט לשאר המסכים."""
import streamlit as st

from src.config import DISPLAY_NAMES
from src.ui import load_report, model_files_exist

st.title("🌸 מזהה הפרחים")
st.subheader("רשת נוירונים שמזהה סוג פרח מתוך תמונה")

st.write(
    "מעלים תמונה של פרח או מצלמים אותו, והמודל מחזיר לאיזה מ-5 הסוגים הוא שייך "
    "ובאיזו רמת ביטחון. המודל הוא רשת נוירונים עמוקה שאומנה על מאגר תמונות של פרחים."
)

st.markdown("**הפרחים שהמודל מכיר:** " + " · ".join(DISPLAY_NAMES.values()))

report = load_report()
if report:
    c1, c2, c3 = st.columns(3)
    c1.metric("דיוק על נתוני הבדיקה", f"{report.data['val_accuracy']:.0%}")
    c2.metric("תמונות באימון", f"{sum(report.data['dataset']['class_counts'].values()):,}")
    c3.metric("פרמטרים במודל", f"{report.data['model']['total_params']:,}")

if not model_files_exist():
    st.warning("המודל עדיין לא הועלה לתיקייה model/, לכן מסך הזיהוי לא יעבוד.", icon="⚠️")

st.divider()
st.markdown("#### לאן ממשיכים?")
c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("app_pages/classify.py", label="זיהוי פרח", icon="🔍")
    st.caption("העלאת תמונה או צילום ממצלמה וקבלת חיזוי")
with c2:
    st.page_link("app_pages/about_model.py", label="על המודל", icon="📊")
    st.caption("גרפי אימון, מטריצת בלבול והיפר-פרמטרים")
with c3:
    st.page_link("app_pages/history.py", label="היסטוריה", icon="🕘")
    st.caption("כל החיזויים שביצעת בביקור הנוכחי")
