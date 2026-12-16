"""מסך 'על המודל': תוצאות האימון, מטריצת בלבול והיפר-פרמטרים, מתוך training_report.json."""
import streamlit as st

from src.ui import load_report

st.title("📊 על המודל")
report = load_report()
if report is None:
    st.error("הקובץ model/training_report.json לא נמצא. הוא נוצר בסוף מחברת האימון.", icon="🚫")
    st.stop()

d = report.data
c1, c2, c3, c4 = st.columns(4)
c1.metric("דיוק (Validation)", f"{d['val_accuracy']:.1%}")
c2.metric("מספר Epochs", d["epochs_run"])
c3.metric("פרמטרים נלמדים", f"{d['model']['trainable_params']:,}")
c4.metric("זמן אימון", f"{d['train_seconds'] / 60:.1f} דק'")

tab_curves, tab_confusion, tab_params, tab_data = st.tabs(
    ["📈 גרפי אימון", "🧩 מטריצת בלבול", "⚙️ היפר-פרמטרים", "🗂️ הנתונים"]
)

with tab_curves:
    st.caption("פער גדול בין עקומת האימון לעקומת הבדיקה מעיד על התאמת יתר (Overfitting).")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Loss: פונקציית השגיאה** (Cross-Entropy)")
        st.line_chart(report.history_frame("loss"))
    with c2:
        st.markdown("**Accuracy: דיוק**")
        st.line_chart(report.history_frame("accuracy"))

with tab_confusion:
    st.caption("כל שורה היא המחלקה האמיתית וכל עמודה היא מה שהמודל חזה. האלכסון הוא החיזויים הנכונים.")
    st.dataframe(report.confusion_frame().style.background_gradient(cmap="Greens", axis=None))
    st.markdown("**Precision ו-Recall לכל מחלקה**")
    st.dataframe(report.per_class_frame().style.format({"Precision": "{:.1%}", "Recall": "{:.1%}"}))

with tab_params:
    st.dataframe(report.hyperparameters_frame())
    st.markdown(f"**ארכיטקטורה:** `{d['model']['name']}` · סה\"כ {d['model']['total_params']:,} פרמטרים")
    st.caption("הגדרת הרשת נמצאת בקובץ src/model_def.py")

with tab_data:
    st.markdown("**מספר תמונות בכל מחלקה**")
    counts = report.per_class_frame()["תמונות במאגר"]
    st.bar_chart(counts, horizontal=True)
    p = d["preprocessing"]
    st.markdown(
        f"**הכנת התמונות:** הקטנה ל-{p['img_size']}×{p['img_size']}, "
        f"נרמול בנוסחה `{p['normalization']}` עם mean={p['mean']} ו-std={p['std']}."
    )
    st.caption(f"נוצר ב-{d['created']} · {d['framework']}")
