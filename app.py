import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from analysis import analyze, label_score
from models import read_image, transcribe

GREEN, YELLOW, RED, BLUE = "#2E9E4F", "#F2B705", "#D93025", "#1565C0"

st.set_page_config(page_title="نبض العميل", page_icon="💙", layout="wide")
st.markdown(f"""<style>
.stApp {{direction:rtl; text-align:right}}
h1,h2,h3 {{text-align:right !important}}
.js-plotly-plot, [data-testid="stDataFrame"] {{direction:ltr}}
.hero {{background:linear-gradient(90deg,#0D47A1,#1E88E5);color:#fff;padding:18px 26px;border-radius:14px;margin-bottom:12px}}
.hero h1 {{color:#fff;margin:0;padding:0;font-size:1.9rem}}
.word {{display:inline-block;margin:3px;padding:3px 10px;border-radius:8px;border-bottom:4px solid}}
.card {{background:#fff;border-radius:12px;padding:14px;border-top:6px solid;text-align:center}}
.card b {{font-size:1.7rem}}
</style>
<div class="hero"><h1>💙 نبض العميل</h1>تحليل آراء العملاء باللهجة الحجازية · Whisper + Qwen</div>""",
            unsafe_allow_html=True)


def level(s):
    if s >= 70:
        return RED, "غاضب / زعلان"
    if s >= 40:
        return YELLOW, "الوضع عادي"
    return GREEN, "راضي"


def heartbeat(labels, scores, key, x_title="الكلمات", times=None):
    x, y = [], []
    for i, s in enumerate(scores):           # شكل نبضة القلب لكل كلمة
        x += [i - .45, i - .2, i - .1, i, i + .12, i + .25, i + .45]
        y += [10, 10, 5, s, 2, 10, 10]
    fig = go.Figure()
    for lo, hi, c in [(0, 40, GREEN), (40, 70, YELLOW), (70, 105, RED)]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=c, opacity=.10, line_width=0)
    fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=BLUE, width=2), hoverinfo="skip")
    hover = [f"{w}<br>{s:.0f}/100 · {level(s)[1]}" + (f"<br>الثانية {times[i]:.1f}" if times else "")
             for i, (w, s) in enumerate(zip(labels, scores))]
    fig.add_scatter(x=list(range(len(scores))), y=scores, mode="markers", text=hover, hoverinfo="text",
                    marker=dict(size=11, color=[level(s)[0] for s in scores]))
    fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      plot_bgcolor="#fff", paper_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(range=[0, 105], title="مستوى الغضب"),
                      xaxis=dict(title=x_title, tickvals=list(range(len(labels))), ticktext=labels,
                                 range=[-.5, min(len(labels), 30) - .5], rangeslider=dict(visible=len(labels) > 30)))
    st.plotly_chart(fig, key=key, width="stretch")


def cards(overall, scores):
    color, name = level(overall)
    items = [("الحالة العامة", name, color), ("الرانك", f"{overall:.0f}/100", color),
             ("أعلى نبضة", f"{max(scores):.0f}", level(max(scores))[0])]
    for col, (title, value, c) in zip(st.columns(3), items):
        col.markdown(f'<div class="card" style="border-color:{c}">{title}<br><b>{value}</b></div>',
                     unsafe_allow_html=True)


def show(text, key, times=None):
    if not text.strip():
        st.warning("ما فيه نص للتحليل")
        return
    words, scores, overall, reason, engine = analyze(text, df)
    cards(overall, scores)
    st.subheader("نبض المكالمة كلمة كلمة")
    t = None
    if times and [w for w, _ in times] == words:     # التوقيت يظهر لو ما عدلت النص
        t = [s for _, s in times]
    heartbeat(words, scores, key, times=t)
    st.markdown("".join(
        f'<span class="word" style="border-color:{level(s)[0]};background:{level(s)[0]}22">{html.escape(w)}</span>'
        for w, s in zip(words, scores)), unsafe_allow_html=True)
    if reason:
        st.info(reason)
    st.caption(f"محرك التحليل: {engine}")


@st.cache_data
def load_data():
    return pd.read_csv("hijazi_combined_dataset.csv")


df = load_data()
t1, t2, t3 = st.tabs(["📊 الداتا الجاهزة", "🎙️ رفع تسجيل", "🖼️ رفع صورة محادثة"])

with t1:
    a, b, c = st.columns(3)
    service = a.selectbox("الخدمة", ["الكل"] + sorted(df.service_category.unique()))
    city = b.selectbox("المدينة", ["الكل"] + sorted(df.city.unique()))
    search = c.text_input("بحث في النص")
    d = df
    if service != "الكل":
        d = d[d.service_category == service]
    if city != "الكل":
        d = d[d.city == city]
    if search:
        d = d[d.text.str.contains(search, regex=False)]
    labeled = d.dropna(subset=["sentiment"])
    if labeled.empty:
        st.warning("ما فيه نتائج")
    else:
        share = labeled.sentiment.value_counts(normalize=True)
        for col, (title, key, color) in zip(st.columns(4), [
                ("عدد الرسائل", None, BLUE), ("غاضب / زعلان", "Negative", RED),
                ("محايد", "Neutral", YELLOW), ("راضي", "Positive", GREEN)]):
            value = f"{len(d):,}" if key is None else f"{share.get(key, 0):.0%}"
            col.markdown(f'<div class="card" style="border-color:{color}">{title}<br><b>{value}</b></div>',
                         unsafe_allow_html=True)
        st.caption("⚠️ معظم الداتا مولدة صناعياً (is_synthetic)، فالنسب ما تمثل عملاء حقيقيين.")
        st.subheader("نبض الرسائل (أول 30)")
        head = labeled.head(30)
        heartbeat([str(i + 1) for i in range(len(head))],
                  [label_score(s, i) for s, i in zip(head.sentiment, head.emotion_intensity)],
                  "data_pulse", "رقم الرسالة")
        st.dataframe(d[["id", "text", "service_category", "city", "sentiment", "emotion",
                        "emotion_intensity", "urgency"]], hide_index=True, width="stretch", height=260)
        rid = st.selectbox("اختر رسالة وحللها كلمة كلمة", d.id,
                           format_func=lambda i: f"{i} · {d.loc[d.id == i, 'text'].iloc[0][:60]}")
        if st.button("حلل الرسالة", type="primary"):
            st.session_state.data_text = d.loc[d.id == rid, "text"].iloc[0]
        if st.session_state.get("data_text"):
            show(st.session_state.data_text, "data_words")


def upload_tab(kind, label, types, extract, preview, button):
    f = st.file_uploader(label, type=types, key=f"{kind}_file")
    if not f:
        return
    preview(f)
    if st.button(button, type="primary", key=f"{kind}_go"):
        try:
            with st.spinner("جاري التفريغ..."):
                result = extract(f.getvalue())
            text, times = result if isinstance(result, tuple) else (result, None)
            st.session_state[f"{kind}_res"] = (f.file_id, times)
            st.session_state[f"{kind}_text"] = text
        except Exception as e:
            st.error(f"ما قدرت أفرغ الملف: {e}")
    res = st.session_state.get(f"{kind}_res")
    if res and res[0] == f.file_id:
        text = st.text_area("النص المفرغ (راجعه وصحح لو احتاج)", key=f"{kind}_text", height=200)
        show(text, f"{kind}_words", res[1])


with t2:
    upload_tab("audio", "ارفع تسجيل المكالمة", ["wav", "mp3", "m4a", "ogg", "flac"],
               transcribe, st.audio, "فرّغ وحلل")
with t3:
    upload_tab("img", "ارفع صورة المحادثة", ["png", "jpg", "jpeg", "webp"],
               read_image, lambda f: st.image(f, width=420), "اقرأ وحلل")
