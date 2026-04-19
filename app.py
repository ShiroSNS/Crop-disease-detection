import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import matplotlib.pyplot as plt
import qrcode
from io import BytesIO

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Crop Disease Detection", page_icon="🌱")

# ------------------ UI STYLE ------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #e8f5e9, #ffffff);
}
h1 { color: #2e7d32; text-align:center; }
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ------------------ LANGUAGE ------------------
if "lang" not in st.session_state:
    st.session_state.lang = "English"

col1, col2 = st.columns([8,1])
with col2:
    if st.button("🌐"):
        st.session_state.lang = "Hindi" if st.session_state.lang == "English" else "English"

lang = st.session_state.lang

# ------------------ TEXT ------------------
text = {
    "English": {
        "title": "🌱 Crop Disease Detection",
        "upload": "Upload or Capture Leaf Image",
        "prediction": "Prediction",
        "confidence": "Confidence",
        "remedy": "Remedy",
        "analysis": "Detailed Analysis",
        "download": "Download Report"
    },
    "Hindi": {
        "title": "🌱 फसल रोग पहचान",
        "upload": "पत्ता अपलोड या फोटो लें",
        "prediction": "परिणाम",
        "confidence": "विश्वास स्तर",
        "remedy": "उपाय",
        "analysis": "विस्तृत विश्लेषण",
        "download": "रिपोर्ट डाउनलोड करें"
    }
}

# ------------------ DATA ------------------
descriptions = {
    "Healthy": {
        "English": "Leaf is healthy with no disease.",
        "Hindi": "पत्ता स्वस्थ है।"
    },
    "Leaf_Spot": {
        "English": "Spots caused by fungal infection.",
        "Hindi": "फंगल संक्रमण के कारण धब्बे।"
    },
    "Blight": {
        "English": "Severe disease damaging leaves.",
        "Hindi": "गंभीर रोग जो पत्तों को नुकसान पहुंचाता है।"
    }
}

remedies = {
    "Healthy": {
        "English": "Maintain proper care.",
        "Hindi": "सही देखभाल करें।"
    },
    "Leaf_Spot": {
        "English": "Remove infected leaves, use fungicide.",
        "Hindi": "संक्रमित पत्ते हटाएं, फंगीसाइड डालें।"
    },
    "Blight": {
        "English": "Remove affected areas and treat.",
        "Hindi": "प्रभावित भाग हटाएं और उपचार करें।"
    }
}

# ------------------ HEADER ------------------
st.markdown(f"<h1>{text[lang]['title']}</h1>", unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
model = tf.keras.models.load_model("plant_disease_model.h5")

with open("class_names.json") as f:
    class_names = json.load(f)

IMG_SIZE = 128

# ------------------ PDF FUNCTION ------------------
def create_pdf(predicted_class, confidence, lang):
    doc = SimpleDocTemplate("report.pdf")
    styles = getSampleStyleSheet()
    content = []

    title = "Crop Disease Report" if lang == "English" else "फसल रोग रिपोर्ट"

    content.append(Paragraph(title, styles['Title']))
    content.append(Spacer(1, 15))

    content.append(Paragraph(f"<b>Prediction:</b> {predicted_class}", styles['Normal']))
    content.append(Paragraph(f"<b>Confidence:</b> {confidence*100:.2f}%", styles['Normal']))

    content.append(Spacer(1, 10))

    content.append(Paragraph(f"<b>Description:</b> {descriptions[predicted_class][lang]}", styles['Normal']))
    content.append(Paragraph(f"<b>Remedy:</b> {remedies[predicted_class][lang]}", styles['Normal']))

    doc.build(content)
    return "report.pdf"

# ------------------ INPUT ------------------
uploaded_file = st.file_uploader(text[lang]["upload"], type=["jpg","png","jpeg"])
camera = st.camera_input("📷 Capture Image")

image = None
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
elif camera:
    image = Image.open(camera).convert("RGB")

# ------------------ MAIN ------------------
if image:
    st.image(image, width=300)

    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    confidence = np.max(prediction)
    predicted_class = class_names[np.argmax(prediction)]

    st.success(f"{text[lang]['prediction']}: {predicted_class}")
    st.write(f"{text[lang]['confidence']}: {confidence*100:.2f}%")

    st.info(remedies[predicted_class][lang])
    st.write(descriptions[predicted_class][lang])

    # ------------------ ANALYSIS ------------------
    st.markdown(f"### 📊 {text[lang]['analysis']}")
    for i, prob in enumerate(prediction[0]):
        label = class_names[i]
        col1, col2 = st.columns([4,1])
        with col1:
            st.write(f"🌿 {label}")
            st.progress(float(prob))
        with col2:
            st.write(f"{prob*100:.2f}%")

    # ------------------ PIE CHART ------------------
    st.markdown("### 🥧 Probability Distribution")

    fig, ax = plt.subplots()
    labels = [c.replace("_", " ") for c in class_names]

    filtered_labels = []
    filtered_values = []

    for i, val in enumerate(prediction[0]):
        if val > 0.01:
            filtered_labels.append(labels[i])
            filtered_values.append(val)

    ax.pie(filtered_values, labels=filtered_labels, autopct='%1.1f%%')
    ax.axis('equal')

    st.pyplot(fig)

    # ------------------ QR CODE ------------------
    st.markdown("### 🔳 Scan QR for Report")

    report_text = f"""
Plant Report 🌱

Prediction: {predicted_class}
Confidence: {confidence*100:.2f}%

Description:
{descriptions[predicted_class][lang]}

Remedy:
{remedies[predicted_class][lang]}

Language: {lang}
"""

    qr = qrcode.make(report_text)
    buffer = BytesIO()
    qr.save(buffer, format="PNG")

    st.image(buffer.getvalue(), width=200)

    # ------------------ PDF DOWNLOAD ------------------
    st.markdown("### 📥 Report Download")

    try:
        pdf_path = create_pdf(predicted_class, confidence, lang)

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        st.download_button(
            label=text[lang]["download"],
            data=pdf_bytes,
            file_name="crop_report.pdf",
            mime="application/pdf"
        )
    except Exception as e:
        st.error(f"PDF Error: {e}")
