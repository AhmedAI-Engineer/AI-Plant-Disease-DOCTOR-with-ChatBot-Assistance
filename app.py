import json
import os

import cv2
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from ultralytics import YOLO

# Page config must be the very first Streamlit call
st.set_page_config(page_title="AI Plant Doctor", page_icon="🌿", layout="centered")

# Load environment variables from .env (fallback to security.env if .env is absent)
if os.path.exists(".env"):
    load_dotenv()
else:
    load_dotenv("security.env")

google_api_key = os.getenv("GOOGLE_API_KEY")


@st.cache_data
def load_disease_info(path: str = "disease_info.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model(path: str = "model.pt"):
    return YOLO(path)


disease_info = load_disease_info()
model = load_model()

# Manually define class names (because model.names is sometimes missing on cloud)
class_names = ["Leaf Spot", "Powdery Mildew", "Rust", "Blight", "Healthy"]

# Streamlit UI
st.title("🌱 AI Plant Doctor")
st.caption("Upload a leaf image to detect disease, symptoms, and treatments!")

# Sidebar for ChatBot
st.sidebar.title("🌿 Chat with Plant Doctor")

if not google_api_key:
    st.sidebar.warning(
        "⚠️ GOOGLE_API_KEY not found. Add it to your .env file to enable the chatbot."
    )
else:
    chat_input = st.sidebar.text_input("Ask a question about plant diseases:")
    if chat_input:
        try:
            # Initialize the Gemini 2.0 Flash client
            client = genai.Client(api_key=google_api_key)
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=chat_input,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=1024,
                ),
            )
            st.sidebar.write(f"Bot Response: {response.text}")
        except Exception as e:
            st.sidebar.error(f"Error generating response: {e}")

# Upload image
uploaded_image = st.file_uploader("📤 Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_image:
    image = Image.open(uploaded_image).convert("RGB")
    st.image(image, caption="🖼️ Uploaded Leaf", use_container_width=True)

    # Run inference
    results = model.predict(image)
    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:
        best_idx = int(boxes.conf.argmax())
        cls_id = int(boxes.cls[best_idx].item())
        confidence = float(boxes.conf[best_idx].item()) * 100

        annotated_bgr = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="🔬 Annotated Detection", use_container_width=True)

        if 0 <= cls_id < len(class_names):
            class_name = class_names[cls_id]
            st.success(f"🔍 **Prediction:** {class_name} ({confidence:.1f}% confidence)")

            if class_name in disease_info:
                info = disease_info[class_name]
                st.markdown("---")
                st.markdown("### 🩺 Symptoms")
                st.info(f"**{info['symptoms']}**")

                st.markdown("### 💊 Treatment")
                st.success(f"**{info['treatment']}**")
            else:
                st.warning("❗ No detailed information found for this disease.")
        else:
            st.warning(f"❗ Predicted class ID {cls_id} is out of bounds for known classes.")
    else:
        st.error("❌ No disease detected in the image.")
