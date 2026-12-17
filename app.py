
import streamlit as st
import numpy as np
import cv2
import json
import tensorflow as tf
import os
import base64
import html

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="AgriPest AI",
    page_icon="🐛",
    layout="wide"
)

# -------------------------------
# FILE PATH CONFIGURATION
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "ip102_pest_model_102.keras")
INFO_PATH = os.path.join(BASE_DIR, "class_info_102.json")
BG_IMAGE_PATH = os.path.join(BASE_DIR, "background.webp")

IMG_SIZE = 128

# -------------------------------
# BACKGROUND IMAGE
# -------------------------------
def set_background(image_path):

    if os.path.exists(image_path):

        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(
                image_file.read()
            ).decode()

        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image:
                    linear-gradient(
                        rgba(0, 0, 0, 0.48),
                        rgba(0, 0, 0, 0.58)
                    ),
                    url("data:image/webp;base64,{encoded}");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}

            .block-container {{
                padding-top: 2rem;
            }}

            h1, h2, h3, p, label {{
                color: white !important;
            }}

            .stMarkdown,
            .stMetric label,
            .stMetric [data-testid="stMetricValue"],
            .stMetric [data-testid="stMetricDelta"] {{
                color: white !important;
            }}

            [data-testid="stFileUploader"] {{
                background: rgba(255, 255, 255, 0.13);
                padding: 15px;
                border-radius: 12px;
            }}

            .stButton > button {{
                background-color: #16a34a;
                color: white;
                border: none;
                border-radius: 10px;
                padding: 10px 25px;
                font-weight: bold;
            }}

            .stButton > button:hover {{
                background-color: #15803d;
                color: white;
                border: none;
            }}

            [data-testid="stSidebar"] {{
                background-color: rgba(0, 0, 0, 0.75);
            }}

            .stAlert {{
                background-color: rgba(22, 163, 74, 0.85);
            }}
            </style>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning(
            "Background image not found. "
            "Please add background.webp to your project folder."
        )

set_background(BG_IMAGE_PATH)

# -------------------------------
# APPLICATION TITLE
# -------------------------------
st.title("🐛 AgriPest AI - Insect Pest Identification")

st.write(
    "Upload an insect image to identify the pest "
    "using the trained CNN model."
)

# -------------------------------
# CHECK REQUIRED FILES
# -------------------------------
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not os.path.exists(INFO_PATH):
    st.error(f"Class information file not found: {INFO_PATH}")
    st.stop()

# -------------------------------
# LOAD CNN MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load CNN model: {e}")
    st.stop()

# Verify model input shape
if tuple(model.input_shape[1:]) != (128, 128, 3):
    st.error(
        f"Unexpected model input shape: {model.input_shape}"
    )
    st.stop()

# -------------------------------
# LOAD CLASS INFORMATION
# -------------------------------
@st.cache_data
def load_class_info():

    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)

    return info["class_ids"], info["class_names"]

try:
    class_ids, class_names = load_class_info()

except Exception as e:
    st.error(f"Unable to load class information: {e}")
    st.stop()

# -------------------------------
# PEST NAME CORRECTIONS
# -------------------------------
PEST_NAME_OVERRIDES = {
    69: "Cicadella viridis (Green leafhopper)"
}

def get_pest_name(index):

    class_id = int(class_ids[index])

    return PEST_NAME_OVERRIDES.get(
        class_id,
        str(class_names[index])
    )

# -------------------------------
# VERIFY MODEL CLASSES
# -------------------------------
num_model_classes = int(model.output_shape[-1])

if (
    num_model_classes != len(class_ids)
    or num_model_classes != len(class_names)
):
    st.error(
        f"Class mismatch! Model predicts {num_model_classes} classes, "
        f"but JSON contains {len(class_ids)} class IDs and "
        f"{len(class_names)} class names."
    )
    st.stop()

# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
def preprocess_image(file_bytes):

    image_array = np.frombuffer(
        file_bytes,
        np.uint8
    )

    img = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if img is None:
        return None, None

    # BGR to RGB
    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # Resize image
    resized = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # Convert to float32
    x = resized.astype(np.float32)

    # IMPORTANT:
    # If training images were normalized using /255.0,
    # uncomment this line:
    # x = x / 255.0

    # Add batch dimension
    x = np.expand_dims(x, axis=0)

    return img, x

# -------------------------------
# IMAGE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload an insect image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    original_img, x = preprocess_image(
        uploaded_file.getvalue()
    )

    if original_img is None:

        st.error(
            "Unable to read the uploaded image. "
            "Please upload another image."
        )

    else:

        col1, col2 = st.columns(2)

        # -------------------------------
        # DISPLAY UPLOADED IMAGE
        # -------------------------------
        with col1:

            st.subheader("Uploaded Image")

            st.image(
                original_img,
                use_container_width=True
            )

        # -------------------------------
        # PEST PREDICTION
        # -------------------------------
        with col2:

            st.subheader("Prediction")

            if st.button(
                "🔍 Identify Pest",
                type="primary"
            ):

                with st.spinner("Analyzing insect image..."):

                    try:

                        # Model prediction
                        probs = model.predict(
                            x,
                            verbose=0
                        )[0]

                        # Top 3 predictions
                        top = np.argsort(probs)[::-1][:3]

                        best = int(top[0])

                        # Predicted class ID
                        predicted_class_no = int(class_ids[best])

                        # Get corrected pest name
                        predicted_name = get_pest_name(best)

                        # Confidence
                        confidence = float(probs[best]) * 100

                        # -------------------------------
                        # DISPLAY MAIN PREDICTION
                        # -------------------------------
                        st.success("Prediction Completed!")

                        safe_name = html.escape(predicted_name)

                        st.markdown("### 🐛 Identified Pest")

                        st.markdown(
                            f"""
                            <div style="
                                background: rgba(0, 0, 0, 0.72);
                                padding: 22px;
                                border-radius: 12px;
                                border: 2px solid #4ade80;
                            ">
                                <h2 style="color:#4ade80;">
                                    {safe_name}
                                </h2>
                                <h3 style="color:white;">
                                    Class Number: {predicted_class_no}
                                </h3>
                                <h3 style="color:white;">
                                    Confidence: {confidence:.2f}%
                                </h3>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.progress(
                            min(max(confidence / 100, 0.0), 1.0)
                        )

                        # -------------------------------
                        # TOP 3 PREDICTIONS
                        # -------------------------------
                        st.subheader("🏆 Top 3 Predictions")

                        for rank, i in enumerate(top, start=1):

                            i = int(i)

                            pest_name = get_pest_name(i)
                            class_number = int(class_ids[i])
                            probability = float(probs[i]) * 100

                            st.write(
                                f"**{rank}. {pest_name}** "
                                f"(Class No: {class_number}) "
                                f"— {probability:.2f}%"
                            )

                            st.progress(
                                min(
                                    max(probability / 100, 0.0),
                                    1.0
                                )
                            )

                    except Exception as e:

                        st.error(
                            f"Prediction failed: {e}"
                        )

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("🐛 About AgriPest AI")

st.sidebar.write(
    """
    AgriPest AI is an insect pest identification
    application developed using a Convolutional
    Neural Network (CNN).

    Upload an insect image to get the model's
    prediction, class number and confidence score.
    """
)

st.sidebar.subheader("Recognized Classes")

for class_id, name in zip(class_ids, class_names):

    display_name = PEST_NAME_OVERRIDES.get(
        int(class_id),
        str(name)
    )

    st.sidebar.write(
        f"{class_id} - {display_name}"
    )

st.sidebar.markdown("---")

st.sidebar.caption(
    "AgriPest AI | CNN Image Classification"
)
