"""נקודת הכניסה של האפליקציה: הגדרות עמוד ותפריט ניווט בין המסכים.
הרצה מקומית:  streamlit run streamlit_app.py"""
import streamlit as st

from src.ui import set_rtl

st.set_page_config(page_title="מזהה הפרחים", page_icon="🌸", layout="wide")
set_rtl()

pages = [
    st.Page("app_pages/home.py", title="דף הבית", icon="🏠", default=True),
    st.Page("app_pages/classify.py", title="זיהוי פרח", icon="🔍"),
    st.Page("app_pages/about_model.py", title="על המודל", icon="📊"),
    st.Page("app_pages/history.py", title="היסטוריה", icon="🕘"),
]
st.navigation(pages, position="top").run()  # תפריט עליון: מתאים גם לטלפון
