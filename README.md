# AI Plant Doctor — Leaf Disease Detection & Advisory Chatbot

A computer vision and conversational AI application built with **YOLOv8 (Ultralytics)**, **Streamlit**, and **Google Gemini 2.0 Flash** that detects plant leaf diseases from uploaded images, maps predictions to structured symptoms and treatment guidance, and provides an interactive sidebar Q&A assistant.

---

## Architecture & Features

- **YOLOv8 Leaf Disease Detection (`app.py` & `model.pt`):** Runs inference on uploaded `.jpg`, `.jpeg`, or `.png` leaf images across **5 classes**:
  - `Leaf Spot`
  - `Powdery Mildew`
  - `Rust`
  - `Blight`
  - `Healthy`
- **Symptom & Treatment Knowledge Base (`disease_info.json`):** Automatically looks up verified symptom descriptions and recommended treatments for the detected disease class.
- **AI Plant Doctor Chatbot (`google-generativeai`):** Integrated Streamlit sidebar assistant powered by `gemini-2.0-flash` for answering follow-up plant care and disease questions.
- **Standalone Local Inference Script (`opencv.py`):** Minimal Ultralytics YOLO runner for loading `model.pt` outside the web UI.

---

## Tech Stack

- **Computer Vision / Deep Learning:** Ultralytics YOLOv8, PyTorch, OpenCV (`opencv-python-headless`), Pillow, NumPy
- **Conversational AI:** Google Generative AI (`gemini-2.0-flash`)
- **Web Interface:** Streamlit
- **Configuration:** `python-dotenv`

---

## Repository Structure

```text
AI-Plant-Disease-DOCTOR-with-ChatBot-Assistance/
├── app.py               # Streamlit web app (YOLOv8 inference + Gemini sidebar chatbot)
├── model.pt             # Trained YOLOv8 weights
├── disease_info.json    # Structured symptoms and treatment recommendations by class
├── opencv.py            # Standalone Ultralytics YOLO inference helper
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
   Set your API key via environment variable (or update `app.py` to read `os.getenv("GOOGLE_API_KEY")` from your local `.env` file — never commit real API keys to version control).

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```
