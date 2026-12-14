
import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(
    page_title="Image Recognition",
    page_icon="🖼️",
    layout="centered"
)

# ---------------- PASTEL THEME ----------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #E3F2FD 0%,
        #FCE4EC 35%,
        #FFF9C4 70%,
        #E8F5E9 100%
    );
    color: #34495E;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Main title */
h1 {
    color: #5677A5 !important;
    text-align: center;
    font-weight: 800 !important;
}

/* Subheadings */
h2, h3 {
    color: #C56B91 !important;
    font-weight: 700 !important;
}

/* Normal text */
p, label, .stMarkdown {
    color: #455A64 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #D9ECFF,
        #FADCE8,
        #FFF4C2,
        #DDF2E1
    );
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #A9D6F5,
        #F4BBD0,
        #F9E79F,
        #B7E4C7
    );
    color: #40546A !important;
    border: none;
    border-radius: 15px;
    font-weight: bold;
    padding: 0.65rem 1.5rem;
    transition: 0.3s;
}

.stButton > button:hover {
    border: 2px solid #C58AA5;
    transform: scale(1.03);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.55);
    padding: 15px;
    border-radius: 15px;
    border: 2px dashed #B5CBEA;
}

/* Camera and image */
[data-testid="stImage"] {
    border-radius: 18px;
    overflow: hidden;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #627D98;
    font-weight: bold;
}

.stTabs [aria-selected="true"] {
    color: #C56B91 !important;
}

/* Success message */
[data-testid="stAlert"] {
    border-radius: 15px;
}

/* Slider */
.stSlider [data-baseweb="slider"] {
    color: #D98BAA;
}

/* Progress bar */
.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #A9D6F5,
        #F4BBD0,
        #F9E79F,
        #B7E4C7
    );
}

/* Prediction cards */
.prediction-card {
    background: rgba(255, 255, 255, 0.65);
    padding: 12px 18px;
    margin: 10px 0;
    border-radius: 14px;
    border-left: 5px solid #E9A9C2;
    box-shadow: 0 3px 10px rgba(100, 120, 150, 0.08);
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODELS ----------------
MODELS = {
    "ViT Base (Google)": "google/vit-base-patch16-224",
    "ResNet-50 (Microsoft)": "microsoft/resnet-50",
}


@st.cache_resource(show_spinner="Loading model (first run downloads it, please wait)...")
def load_classifier(model_id: str):
    return pipeline("image-classification", model=model_id)


# ---------------- SIDEBAR ----------------
st.sidebar.header("🎨 Settings")

model_name = st.sidebar.selectbox(
    "Choose Model",
    list(MODELS.keys())
)

top_k = st.sidebar.slider(
    "Number of predictions",
    1, 10, 5
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "🌸 Models are trained on ImageNet (1,000 everyday object classes)."
)


# ---------------- MAIN ----------------
st.title("🖼️ Image Recognition")

st.markdown(
    "<p style='text-align:center; font-size:17px;'>"
    "✨ Upload an image or take a photo, "
    "and let AI recognize what it sees! ✨"
    "</p>",
    unsafe_allow_html=True
)

st.write("")

tab_upload, tab_camera = st.tabs(
    ["📁 Upload Image", "📷 Camera"]
)

image = None

with tab_upload:
    file = st.file_uploader(
        "Choose your image",
        type=["jpg", "jpeg", "png", "webp", "bmp"]
    )

    if file:
        image = Image.open(file).convert("RGB")

with tab_camera:
    photo = st.camera_input("Take a picture")

    if photo:
        image = Image.open(photo).convert("RGB")


# ---------------- IMAGE RECOGNITION ----------------
if image is not None:

    st.image(
        image,
        caption="🌷 Your Uploaded Image",
        use_container_width=True
    )

    if st.button("🔍 Recognize Image", type="primary"):

        classifier = load_classifier(MODELS[model_name])

        with st.spinner("✨ AI is analyzing your image..."):
            results = classifier(image, top_k=top_k)

        best = results[0]

        st.success(
            f"🌟 Top Prediction: {best['label']} "
            f"({best['score'] * 100:.2f}%)"
        )

        st.subheader("🌈 All Predictions")

        for r in results:

            st.markdown(
                f"""
                <div class="prediction-card">
                    <b>🌸 {r['label']}</b>
                    <span style="float:right;">
                        {r['score'] * 100:.2f}%
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(float(r["score"]))

else:
    st.info(
        "👆 Upload an image or use your camera to get started!"
    )

st.markdown("---")

st.markdown(
    "<p style='text-align:center; color:#8297B0;'>"
    "🌸 Powered by Hugging Face Transformers | Made with Streamlit 💗"
    "</p>",
    unsafe_allow_html=True
)
