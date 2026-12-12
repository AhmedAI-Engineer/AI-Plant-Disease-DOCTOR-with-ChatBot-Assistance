# AI Plant Doctor — Leaf Disease Detection & Advisory Chatbot

🌐 **Live Web App:** [ahmedai-engineer.github.io/AI-Plant-Disease-DOCTOR-with-ChatBot-Assistance](https://ahmedai-engineer.github.io/AI-Plant-Disease-DOCTOR-with-ChatBot-Assistance/)

A computer vision and conversational AI application built with **YOLOv8 (Ultralytics)**, **Streamlit**, **FastAPI**, and **Google Gemini 2.0 Flash** (`google-genai`) that detects plant leaf diseases from uploaded images, renders annotated predictions with confidence scores, maps detections to structured symptoms and treatment guidance, and provides an interactive advisory assistant—including a live zero-setup web demo.

---

## Architecture & Features

- **YOLOv8 Leaf Disease Detection (`app.py` & `model.pt`):** Runs inference on uploaded `.jpg`, `.jpeg`, or `.png` leaf images across **5 classes**:
  - `Leaf Spot`
  - `Powdery Mildew`
  - `Rust`
  - `Blight`
  - `Healthy`
  Displays the highest-confidence detection with its confidence percentage and renders the annotated bounding-box image.
- **Caching & Configuration (`app.py`):** Uses `@st.cache_resource` for loading `YOLO("model.pt")` and `@st.cache_data` for `disease_info.json`, with `st.set_page_config(...)` as the first Streamlit call.
- **Symptom & Treatment Knowledge Base (`disease_info.json`):** Automatically looks up verified symptom descriptions and recommended treatments for the detected disease class.
- **AI Plant Doctor Chatbot (`google-genai`):** Integrated Streamlit sidebar assistant powered by `gemini-2.0-flash` (`max_output_tokens=1024`) using `from google import genai`, with clean sidebar validation when `GOOGLE_API_KEY` is missing.
- **Standalone CLI Inference Script (`opencv.py`):** OpenCV + Ultralytics YOLO CLI script supporting image files and live webcam feeds.

---

## Tech Stack

- **Computer Vision / Deep Learning:** Ultralytics YOLOv8, PyTorch, OpenCV (`opencv-python-headless` for the web app; `opencv-python` with GUI support if running `opencv.py` locally), Pillow, NumPy
- **Conversational AI:** Google GenAI SDK (`google-genai`, `gemini-2.0-flash`)
- **Web Interface:** Streamlit
- **Configuration:** `python-dotenv`

---

## Repository Structure

```text
AI-Plant-Disease-DOCTOR-with-ChatBot-Assistance/
├── docs/
│   └── index.html       # Live interactive web app (leaf detector, 5 sample scans, Plant Doctor chat)
├── backend/
│   ├── main.py          # FastAPI server wrapping YOLOv8 model.pt + Gemini 2.0 Flash (/predict, /chat)
│   └── requirements.txt # FastAPI + YOLOv8 server dependencies
├── app.py               # Streamlit web app (YOLOv8 inference + Gemini sidebar chatbot)
├── model.pt             # Trained YOLOv8 weights
├── disease_info.json    # Structured symptoms and treatment recommendations by class
├── opencv.py            # CLI Ultralytics YOLO inference script (image or webcam)
├── render.yaml          # Render Web Service config for FastAPI backend
├── vercel.json          # Vercel static config for docs/index.html
├── .env.example         # Environment variable template for GOOGLE_API_KEY
├── requirements.txt     # Python dependencies
├── .devcontainer/       # Dev container configuration
└── README.md
```

---

## Setup & Local Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/AhmedAI-Engineer/AI-Plant-Disease-DOCTOR-with-ChatBot-Assistance.git
   cd AI-Plant-Disease-DOCTOR-with-ChatBot-Assistance
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key**
   Copy `.env.example` to `.env` and add your Gemini API key (the app loads `.env` via `load_dotenv()`, falling back to `security.env` if `.env` is absent):
   ```bash
   cp .env.example .env
   ```
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```
   *(Never commit real API keys to version control.)*

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

5. **Run standalone CLI inference (`opencv.py`)**
   Run inference on an image file or webcam stream (note: `cv2.imshow` requires a desktop environment with OpenCV GUI support):
   ```bash
   # Image file
   python opencv.py --source path/to/leaf.jpg

   # Webcam (default source 0; press 'q' to quit)
   python opencv.py --source 0

   # Optional custom model path and confidence threshold
   python opencv.py --source path/to/leaf.jpg --model model.pt --conf 0.25
   ```
