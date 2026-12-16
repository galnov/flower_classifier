"""מסך ההיסטוריה: כל החיזויים שבוצעו בביקור הנוכחי."""
import streamlit as st

from src.history import PredictionHistory

st.title("🕘 היסטוריית חיזויים")
history = PredictionHistory()

if len(history) == 0:
    st.info("עדיין לא בוצעו חיזויים. אפשר להתחיל במסך הזיהוי.", icon="ℹ️")
    st.page_link("app_pages/classify.py", label="למסך הזיהוי", icon="🔍")
    st.stop()

c1, c2 = st.columns([3, 1])
c1.markdown(f"**בוצעו {len(history)} חיזויים**")
if c2.button("🗑️ נקה היסטוריה", width="stretch"):
    history.clear()
    st.toast("ההיסטוריה נמחקה")
    st.rerun()

counts = history.counts_by_class()
for col, (name, n) in zip(st.columns(len(counts)), counts.items()):
    col.metric(name, n, border=True)

COLS = 4
for start in range(0, len(history), COLS):
    cols = st.columns(COLS)
    for col, entry in zip(cols, history.entries[start:start + COLS]):
        with col.container(border=True):
            st.image(entry.thumbnail, width="stretch")
            st.markdown(f"**{entry.top.display}**")
            mark = "🤔 לא בטוח" if entry.uncertain else "✅"
            st.caption(f"{entry.top.probability:.0%} · {entry.time} · {mark}")
