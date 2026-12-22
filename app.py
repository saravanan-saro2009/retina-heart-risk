import streamlit as st, numpy as np, cv2, tensorflow as tf, tempfile, datetime
import matplotlib.cm as cm
from PIL import Image
from fpdf import FPDF
from fundus_check import looks_like_fundus

import os, urllib.request, urllib.error

MODEL_SOURCES = {
    "v3": (
        "risk_model_v3.keras",
        "https://huggingface.co/SARo0/retina-heart-risk/resolve/main/risk_model_v3.keras",
    ),
    "v4": (
        "risk_model_v4.keras",
        "https://huggingface.co/SARo0/retina-heart-risk-v4/resolve/main/risk_model_v4.keras",
    ),
}

IMG = 320


def crop_black(img, tol=10):
    m = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > tol
    if m.sum() == 0:
        return img
    ys, xs = np.where(m)
    return img[ys.min():ys.max()+1, xs.min():xs.max()+1]


NAMES = ['Low', 'Moderate', 'High']


@st.cache_resource
def load(model_version):
    def load_model_file(version):
        model_path, model_url = MODEL_SOURCES[version]
        if not os.path.exists(model_path):
            urllib.request.urlretrieve(model_url, model_path)
        return tf.keras.models.load_model(
            model_path,
            safe_mode=False,
            custom_objects={'preprocess_input': tf.keras.applications.resnet50.preprocess_input},
        )

    try:
        model = load_model_file(model_version)
    except (KeyError, OSError, ValueError, urllib.error.URLError):
        if model_version != "v4":
            raise
        model_version = "v3"
        model = load_model_file(model_version)
    base = [l for l in model.layers if l.name.startswith('resnet50')][0]
    idx = model.layers.index(base)
    last = base.get_layer('conv5_block3_out')
    gm = tf.keras.Model(base.input, [last.output, base.output])
    head = tf.keras.Sequential(model.layers[idx + 1:])
    return gm, head, model_version


def preprocess(img, size=IMG):
    img = crop_black(img)
    img = cv2.resize(img, (size, size))
    return cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), size / 30), -4, 128)


def gradcam(img, gm, head):
    x = tf.keras.applications.resnet50.preprocess_input(img[None].astype('float32'))
    with tf.GradientTape() as tape:
        conv, feat = gm(x)
        tape.watch(conv)
        preds = head(feat)
        score = preds[:, tf.argmax(preds[0])]
    g = tape.gradient(score, conv)
    w = tf.reduce_mean(g, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1)[0]).numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (IMG, IMG))
    heat = cm.jet(cam)[..., :3]
    return 0.6 * (img / 255.0) + 0.4 * heat, preds.numpy()[0]


def vessel_map(img):
    g = cv2.resize(img, (IMG * 2, IMG * 2))[:, :, 1]
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    _, m = cv2.threshold(bh, 12, 255, cv2.THRESH_BINARY)
    return m


def clinical_score(age, sex, sbp, chol, hdl, smoker, diabetes):
    pts = (0 if age < 40 else 1 if age < 50 else 2 if age < 60 else 3 if age < 70 else 4)
    pts += 1 if sex == 'Male' else 0
    pts += 0 if sbp < 120 else 1 if sbp < 140 else 2 if sbp < 160 else 3
    pts += 0 if chol < 200 else 1 if chol < 240 else 2
    pts += 1 if hdl < 40 else 0
    pts += 2 if smoker else 0
    pts += 2 if diabetes else 0
    return pts / 15


def level(s):
    return 'Low' if s < 0.33 else 'Moderate' if s < 0.66 else 'High'


def make_pdf(
    orig, overlay, vessels, name, age, model_version, retina_risk, clin_risk,
    final_risk, final_score, probs,
):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 16)
    pdf.cell(0, 10, 'Retinal Heart Risk Screening Report', new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', '', 11)
    pdf.cell(0, 7, f'Patient: {name}   Age: {age}   Date: {datetime.date.today()}', new_x='LMARGIN', new_y='NEXT')
    pdf.cell(0, 7, f'AI model: Model {model_version[1:]}', new_x='LMARGIN', new_y='NEXT')
    pdf.ln(3)
    tmp = tempfile.mkdtemp()
    for i, (im, nm) in enumerate([(orig, 'orig'), (overlay, 'cam'), (vessels, 'ves')]):
        im = im if im.dtype == np.uint8 else (im * 255).astype(np.uint8)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f'{tmp}/{nm}.png', cv2.resize(im, (300, 300)))
        pdf.image(f'{tmp}/{nm}.png', x=10 + i * 63, y=pdf.get_y(), w=60)
    pdf.ln(65)
    pdf.set_font('Helvetica', 'B', 11)
    pdf.cell(0, 7, 'Left: retina | Middle: Grad-CAM | Right: vessel map', new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(0, 8, f'Retina AI risk: {retina_risk}  (Low {probs[0]:.0%}, Moderate {probs[1]:.0%}, High {probs[2]:.0%})', new_x='LMARGIN', new_y='NEXT')
    pdf.cell(0, 8, f'Clinical factors risk: {clin_risk}', new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, f'Final combined risk: {final_risk} ({final_score:.0%})', new_x='LMARGIN', new_y='NEXT')
    pdf.ln(4)
    pdf.set_font('Helvetica', 'I', 10)
    pdf.multi_cell(0, 6, 'Prototype for screening research only. Not a medical diagnosis. Please consult a doctor.')
    return bytes(pdf.output())


st.title("AI-Based Heart Attack Risk Prediction Using Retinal Eye Images")
st.caption("Prototype for screening research. Not a medical diagnosis.")

with st.sidebar:
    selected_model = st.selectbox(
        "AI model",
        options=["v4", "v3"],
        format_func=lambda version: f"Model {version[1:]}",
    )
    st.header("Clinical data")
    name = st.text_input("Patient name", "Demo Patient")
    age = st.slider("Age", 20, 90, 50)
    sex = st.radio("Sex", ['Male', 'Female'], horizontal=True)
    sbp = st.slider("Systolic BP (mmHg)", 90, 200, 120)
    chol = st.slider("Total cholesterol (mg/dL)", 120, 320, 190)
    hdl = st.slider("HDL cholesterol (mg/dL)", 20, 100, 50)
    smoker = st.checkbox("Smoker")
    diabetes = st.checkbox("Diabetes")

gm, head, loaded_model = load(selected_model)
if loaded_model != selected_model:
    st.warning(f"Model 4 could not be loaded; using Model {loaded_model[1:]} instead.")

f = st.file_uploader("Upload a retinal fundus image", type=['png', 'jpg', 'jpeg'])
if f:
    original = np.array(Image.open(f).convert('RGB'))
    if not looks_like_fundus(original):
        st.error("This does not look like a retinal fundus image. Please upload a colour retina photo (dark background, round reddish eye).")
        st.image(original, width=250)
        st.stop()
    overlay, p = gradcam(preprocess(original), gm, head)
    ves = vessel_map(original)

    retina_score = float(p[1] * 0.5 + p[2] * 1.0)
    clin = clinical_score(age, sex, sbp, chol, hdl, smoker, diabetes)
    final = 0.6 * retina_score + 0.4 * clin
    retina_risk, clin_risk, final_risk = ('High' if p[2] > 0.4 else NAMES[p.argmax()]), level(clin), level(final)

    c1, c2, c3 = st.columns(3)
    c1.image(original, caption="Uploaded image")
    c2.image(overlay, caption="Grad-CAM (red = important)")
    c3.image(ves, caption="Vessel map")

    {'Low': st.success, 'Moderate': st.warning, 'High': st.error}[final_risk](
        f"Final combined risk: {final_risk} ({final:.0%})")
    m1, m2 = st.columns(2)
    m1.metric("Retina AI", retina_risk, f"{p[NAMES.index(retina_risk)]:.0%} probability", delta_color="off")
    m2.metric("Clinical factors", clin_risk, f"{clin:.0%} score", delta_color="off")
    st.bar_chart({n: float(v) for n, v in zip(NAMES, p)})

    pdf = make_pdf(
        original, overlay, ves, name, age, loaded_model, retina_risk, clin_risk,
        final_risk, final, p,
    )
    st.download_button("Download patient report (PDF)", pdf, "risk_report.pdf", "application/pdf")
    st.caption("Combined risk = 60% retina AI + 40% simplified clinical score (demo weights, not validated).")