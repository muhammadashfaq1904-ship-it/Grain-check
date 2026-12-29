import streamlit as st
import cv2
import numpy as np
import joblib
from rice import features, segment

st.set_page_config(page_title="GrainCheck | Rice identification", page_icon="🌾", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()

st.markdown("""
<style>
/* Force high-contrast text regardless of the Streamlit Cloud theme */
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
[data-testid="stHeader"], .stApp, .stApp * {
    color: #17251f !important;
}
.stApp, [data-testid="stAppViewContainer"] {
    background: #f6f8f5 !important;
}
[data-testid="stHeader"] { background: #f6f8f5 !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
label, .stCaption, small {
    color: #17251f !important;
    opacity: 1 !important;
}
[data-testid="stMetric"], [data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 1px solid #d5ded8 !important;
    border-radius: 14px !important;
}
[data-testid="stMetric"] label,
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #17251f !important;
    opacity: 1 !important;
}
.stButton button {
    background: #245b43 !important;
    color: #ffffff !important;
    border: 1px solid #245b43 !important;
}
.block-container { max-width: 1120px; padding-top: 2.2rem; }
h1 { letter-spacing: -1.5px; }
</style>
""", unsafe_allow_html=True)

st.caption("GRAINCHECK  /  EXPERIMENTAL RICE IDENTIFICATION")
st.title("Identify your rice grains.")
st.write("Upload a clear top-down photograph of separated grains. This trial model estimates the proportions of PK-1121 and 1509.")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("1. Upload a sample")
    uploaded = st.file_uploader("Choose a rice image", type=["jpg", "jpeg", "png", "webp"], help="Use a plain, contrasting background. Spread grains apart so they do not overlap.")
    if uploaded:
        st.image(uploaded, caption="Image selected", use_container_width=True)
        analyse = st.button("Analyse sample", type="primary", use_container_width=True)
    else:
        st.info("Add a JPG, PNG or WEBP image to begin.")
        analyse = False

with right:
    st.subheader("2. Analysis")
    if analyse and uploaded:
        file_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            st.error("The image could not be read. Try another JPG or PNG.")
        else:
            h, w = image.shape[:2]
            if max(h, w) > 5000:
                scale = 5000 / max(h, w)
                image = cv2.resize(image, (int(w * scale), int(h * scale)))
            with st.spinner("Detecting and measuring separate grains…"):
                contours = segment(image)
                if not contours:
                    st.error("No separate grains were detected. Try a sharper, brighter photo with grains spread apart on a plain background.")
                else:
                    X = np.asarray([features(image, contour) for contour in contours])
                    predictions = model.predict(X)
                    counts = {label: int(np.sum(predictions == label)) for label in model.classes_}
                    total = len(predictions)
                    percentages = {
                        ("1509" if label == "cat-1509" else str(label)): counts[label] / total * 100
                        for label in model.classes_
                    }
                    leading = max(counts, key=counts.get)
                    leading_name = "1509" if leading == "cat-1509" else str(leading)
                    st.markdown("#### Largest estimated share")
                    st.subheader(leading_name)
                    st.caption(f"{counts[leading] / total * 100:.1f}% of detected grains")
                    for label, pct in percentages.items():
                        st.write(f"**{label}** — {pct:.1f}%")
                        st.progress(int(round(pct)))
                    m1, m2 = st.columns(2)
                    m1.metric("Separate grains measured", total)
                    m2.metric("Touching / skipped", "Not calculated")
                    outlined = image.copy()
                    cv2.drawContours(outlined, contours, -1, (40, 125, 75), 3)
                    st.image(cv2.cvtColor(outlined, cv2.COLOR_BGR2RGB), caption="Green outlines show grains included in the estimate", use_container_width=True)
                    st.success("Analysis complete. Treat these percentages as experimental estimates, not verified grade results.")
    else:
        st.info("Your estimated variety mix and grain-detection preview will appear here after analysis.")

st.divider()
st.warning("Experimental model only. The original project README reports about 55% balanced accuracy on held-out testing (50% is chance-level for two classes). Do not use this app for commercial grading, purchasing, pricing, export certification, or other consequential quality decisions.")
st.caption("Images are processed in memory by this app and are not written to a database. Hosting on Streamlit Community Cloud means images are sent to the hosted app for processing.")
