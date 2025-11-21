# task_3_code.py
import os
import io
import json
import tempfile
import streamlit as st
import pdfplumber
from docx import Document
from pdf2image import convert_from_bytes
from PIL import Image
import pytesseract

from google.cloud import aiplatform
from google.oauth2 import service_account
from vertexai.generative_models import GenerativeModel

# Initialize Vertex AI with our service account credentials
SERVICE_ACCOUNT_FILE = "service_account.json"   # This file must be in the task_3 folder

credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE
)

aiplatform.init(
    project=credentials.project_id,
    location="us-central1",
    credentials=credentials
)

gemini_model = GenerativeModel("gemini-2.5-flash")

# Set up the Streamlit web interface

st.set_page_config(page_title="Task 3 - GLR Pipeline", layout="wide")
st.title("Task 3 — GLR Pipeline (Vertex AI + Streamlit)")

st.markdown("""
This tool lets you:
1. Upload a **.docx template** containing placeholders like `[XM8_CLAIM_NUM]`
2. Upload **photo-report PDFs**
3. Automatically extract data using **Vertex AI Gemini**
4. Edit extracted values
5. Generate a final filled **.docx report**
""")

# Functions to extract text from PDF files

def extract_text_from_pdf(pdf_bytes):
    """Try to extract text from PDF, use OCR if the PDF is image-based"""
    text = ""
    
    # First, try the fast method with pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text += page_text + "\n"
    except:
        pass

    # If that didn't work, the PDF might be scanned images, so use OCR
    if len(text.strip()) == 0:
        try:
            images = convert_from_bytes(pdf_bytes)
            chunks = []
            for img in images:
                chunks.append(pytesseract.image_to_string(img))
            text = "\n".join(chunks)
        except:
            return ""

    return text


def extract_all_pdfs(uploaded_files):
    combined = ""
    per_file = {}

    for f in uploaded_files:
        pdf_bytes = f.read()
        t = extract_text_from_pdf(pdf_bytes)
        per_file[f.name] = t
        combined += f"\n--- File: {f.name} ---\n{t}\n"

    return combined, per_file

# Find placeholders in the Word document template

import re

def extract_placeholders(doc: Document):
    """Look for placeholders like [XM8_FIELD] throughout the document"""
    
    found = set()
    pattern = r"\[([A-Za-z0-9_]+)\]"  # Matches things like [CLAIM_NUMBER]

    def scan(text):
        for m in re.findall(pattern, text):
            found.add(m)

    # Check all paragraphs in the document
    for para in doc.paragraphs:
        scan(para.text)

    # Also check any tables that might be in the document
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                scan(cell.text)

    return sorted(found)

# Use Vertex AI Gemini to extract field values from the PDF text

def call_vertex_gemini(extracted_text, placeholders):
    """Use Vertex AI Gemini and ALWAYS return valid JSON mapping."""

    import json
    import re

    schema = {p: "" for p in placeholders}

    prompt = f"""
Extract values for each field from the report text.

RULES:
- You MUST return ONLY JSON.
- No markdown.
- No text outside JSON.
- Follow EXACT schema.
- If a value is missing, return "".

JSON_SCHEMA:
{json.dumps(schema, indent=2)}

REPORT_TEXT:
\"\"\"{extracted_text[:25000]}\"\"\"
"""

    try:
        response = gemini_model.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": 2048,
                "response_mime_type": "application/json"
            }
        )

        raw = response.text.strip()

        # -------- 1️⃣ Remove Markdown Fences --------
        raw = raw.replace("```json", "").replace("```", "").strip()

        # -------- 2️⃣ Extract JSON using Regex --------
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            raw = match.group(0)

        # -------- 3️⃣ Attempt to Parse JSON --------
        try:
            data = json.loads(raw)
        except:
            # -------- 4️⃣ Repair Common JSON Issues --------
            repaired = re.sub(r",\s*}", "}", raw)     # trailing commas
            repaired = re.sub(r",\s*]", "]", repaired)

            try:
                data = json.loads(repaired)
            except:
                data = {}

        # --------Ensure All Placeholders Exist --------
        clean_map = {}
        for key in placeholders:
            val = data.get(key, "")
            if val is None:
                val = ""
            clean_map[key] = str(val)

        return clean_map

    except Exception as e:
        st.error(f"Gemini Final Error → {e}")
        return {p: "" for p in placeholders}

# Replace placeholders in the Word document with actual values

def replace_placeholders_in_docx(doc: Document, mapping: dict):
    """Replace all [PLACEHOLDER] text with the actual values"""
    import re

    def replace_para(para):
        # Get all the text from this paragraph
        full_text = "".join(run.text for run in para.runs)
        new_text = full_text
        
        # Replace each placeholder with its value
        for k, v in mapping.items():
            new_text = re.sub(rf"\[{re.escape(k)}\]", v, new_text)

        # If we made changes, update the paragraph
        if new_text != full_text:
            for run in para.runs:
                run.text = ""
            para.runs[0].text = new_text

    # Process all paragraphs
    for para in doc.paragraphs:
        replace_para(para)

    # Also process any tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    replace_para(para)

    return doc

# Main application interface

uploaded_docx = st.file_uploader("Upload .docx Template", type=["docx"])
uploaded_pdfs = st.file_uploader("Upload Photo-Report PDFs", type=["pdf"], accept_multiple_files=True)


if uploaded_docx:

    doc_bytes = uploaded_docx.read()
    doc = Document(io.BytesIO(doc_bytes))

    st.subheader("Detected Template Placeholders")
    placeholders = extract_placeholders(doc)
    st.write(placeholders)

    if uploaded_pdfs:

        st.subheader("Extracting Text from PDFs...")
        with st.spinner("Processing PDFs..."):
            combined_text, file_texts = extract_all_pdfs(uploaded_pdfs)

        st.text_area("Extracted PDF Text (Preview)", combined_text[:5000], height=300)

        # Button to run AI extraction
        if st.button("Run Gemini Extraction"):
            mapping = call_vertex_gemini(combined_text, placeholders)

            # Remember the results so they don't disappear when the page refreshes
            st.session_state["mapping_ready"] = True
            st.session_state["mapping"] = mapping
            st.session_state["field_values"] = mapping.copy()

        # Show the extracted values in editable text boxes
        if st.session_state.get("mapping_ready", False):
            st.success("Gemini Extraction Complete")
            st.subheader("Editable Extracted Values")

            # Create input fields for each placeholder
            for key in placeholders:
                st.session_state["field_values"][key] = st.text_input(
                    key,
                    st.session_state["field_values"][key],
                    key=f"input_{key}"
                )

            # Button to create the final document
            if st.button("Fill Template and Download"):
                final_map = st.session_state["field_values"]

                filled_doc = replace_placeholders_in_docx(
                    Document(io.BytesIO(doc_bytes)),
                    final_map
                )

                out_stream = io.BytesIO()
                filled_doc.save(out_stream)
                out_stream.seek(0)

                os.makedirs("task_3_output", exist_ok=True)
                output_filename = f"filled_{uploaded_docx.name}"

                with open(f"task_3_output/{output_filename}", "wb") as f:
                    f.write(out_stream.getvalue())

                st.success("DOCX Successfully Generated!")

                st.download_button(
                    label="⬇ Download Final Filled DOCX",
                    data=out_stream.getvalue(),
                    file_name=output_filename,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                )

else:
    st.info("Upload a .docx template to begin.")
