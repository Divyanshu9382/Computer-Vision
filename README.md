# Divyanshu AI Engineer Assignment

This repository contains three computer vision and AI tasks demonstrating image processing, change detection, and document automation using Vertex AI.

## 📋 Project Overview

- **Task 1**: Thermal-RGB Image Alignment using OpenCV
- **Task 2**: Before/After Change Detection 
- **Task 3**: GLR Pipeline - PDF to DOCX Automation with Vertex AI Gemini

## 🛠️ Requirements

- **Python Version**: 3.8+
- **Operating System**: Windows/Linux/macOS
- **Additional Tools**: 
  - Tesseract OCR (for Task 3)
  - Google Cloud Service Account (for Task 3)

## 📁 Project Structure

```
Divyanshu_AI_Engineer_Assignment/
├── task_1/
│   ├── task_1_input/          # DJI thermal/RGB image pairs
│   ├── task_1_output/         # Aligned thermal images
│   └── task_1_code.py         # Image alignment script
├── task_2/
│   ├── task_2_input/          # Before/after image pairs
│   ├── task_2_output/         # Change detection results
│   └── task_2_code.py         # Change detection script
├── task_3/
│   ├── task_3_output/         # Generated DOCX files
│   ├── service_account.json   # Google Cloud credentials
│   └── task_3_code.py         # Streamlit GLR pipeline
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Installation & Setup

### 1. Clone Repository
```bash
git clone <repository-url>
cd Divyanshu_AI_Engineer_Assignment
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Additional Setup for Task 3
- Install Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- Place your `service_account.json` file in the `task_3/` folder
- Ensure Google Cloud Vertex AI is enabled for your project

## 📖 Task Descriptions & Usage

### Task 1: Thermal-RGB Image Alignment

**Purpose**: Aligns thermal images to corresponding RGB images using feature matching and homography.

**Input**: DJI drone image pairs (thermal `_T.JPG` and RGB `_Z.JPG`)

**Algorithm**: 
- ORB feature detection
- RANSAC homography estimation
- Perspective transformation

**Usage**:
```bash
cd task_1
python task_1_code.py
```

**Output**: Aligned thermal images saved as `{ID}_AT.JPG` in `task_1_output/`

### Task 2: Before/After Change Detection

**Purpose**: Detects and highlights changes between before/after image pairs.

**Input**: Image pairs (`image.jpg` and `image~2.jpg`)

**Algorithm**:
- Image differencing
- Morphological operations
- Contour detection and bounding box annotation

**Usage**:
```bash
cd task_2
python task_2_code.py
```

**Output**: Annotated images with red bounding boxes around changes, saved as `{ID}~3.jpg`

### Task 3: GLR Pipeline (PDF to DOCX Automation)

**Purpose**: Automated document processing pipeline that extracts data from PDF reports and fills DOCX templates using AI.

**Features**:
- PDF text extraction (pdfplumber + OCR fallback)
- Placeholder detection in DOCX templates (`[FIELD_NAME]`)
- **Vertex AI Gemini** integration for intelligent data extraction
- Interactive Streamlit web interface
- Editable field values before final generation

**LLM Details**:
- **Model**: Google Vertex AI Gemini 2.5 Flash
- **Mode**: JSON-constrained output for structured data extraction
- **Purpose**: Automatically maps extracted PDF text to template placeholders
- **Fallback**: Manual editing interface for corrections

**Usage**:
```bash
cd task_3
streamlit run task_3_code.py
```

**Workflow**:
1. Upload DOCX template with placeholders like `[XM8_CLAIM_NUM]`
2. Upload PDF report files
3. Click "Run Gemini Extraction" to auto-extract field values
4. Edit extracted values in the web interface
5. Download completed DOCX file

**Output**: Filled DOCX templates saved in `task_3_output/`

## 🔧 Configuration

### Task 3 Vertex AI Setup
1. Create a Google Cloud project
2. Enable Vertex AI API
3. Create a service account with Vertex AI permissions
4. Download the service account JSON key
5. Place as `task_3/service_account.json`

### Tesseract OCR Path (if needed)
Update the Tesseract path in your system environment or modify the code:
```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

## 🎯 Key Features

- **Robust Image Processing**: Feature-based alignment and morphological change detection
- **AI-Powered Automation**: Vertex AI Gemini for intelligent document processing
- **User-Friendly Interface**: Streamlit web app with real-time editing
- **Error Handling**: Comprehensive fallbacks for OCR and feature detection
- **Scalable Architecture**: Modular design for easy extension

## 📊 Performance Notes

- **Task 1**: Handles varying image sizes and lighting conditions
- **Task 2**: Filters noise with configurable area thresholds
- **Task 3**: Processes large PDFs with 28K character limit for AI processing

## 🐛 Troubleshooting

### Common Issues:
1. **Task 1**: "Not enough features" → Ensure images have sufficient detail/contrast
2. **Task 2**: No changes detected → Adjust threshold values in `detect_changes()`
3. **Task 3**: Vertex AI errors → Verify service account permissions and API quotas

### Dependencies:
- OpenCV installation issues → Use `pip install opencv-python opencv-contrib-python`
- Streamlit not found → Ensure virtual environment is activated

## 📝 License

This project is part of an AI Engineer assignment and is intended for evaluation purposes.