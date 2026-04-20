import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

cnn_model = load_model("models/cnn_helmet_keras.h5")
mobilenetv2_model = load_model("models/mobilenetv2_helmet.h5")
mobilenetv3_model = load_model("models/mobilenetv3_small_helmet.h5")

IMG_SIZE = (128, 128)

def predict_helmet(img, model_name):
   
    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if model_name == "CNN":
        prob = cnn_model.predict(img_array)[0][0]
    elif model_name == "MobileNetV2":
        prob = mobilenetv2_model.predict(img_array)[0][0]
    else:
        prob = mobilenetv3_model.predict(img_array)[0][0]

    if prob < 0.5:
        label = "✅ With Helmet"
        confidence = f"{(1 - prob) * 100:.2f}%"
    else:
        label = "❌ Without Helmet"
        confidence = f"{prob * 100:.2f}%"

    return label, confidence


# ================== BLOCKS UI ==================

with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown(
        """
        # 🪖 Helmet Detection System  
        ### AI-powered safety compliance checker

        Upload an image, select a model, and detect  
        whether the person **is wearing a helmet or not**.
        """
    )

    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Upload Image")
            model_select = gr.Dropdown(
                ["CNN", "MobileNetV2", "MobileNetV3 Small"],
                value="MobileNetV2",
                label="Select Model"
            )
            submit_btn = gr.Button("🔍 Detect Helmet", variant="primary")

        with gr.Column():
            label_output = gr.Textbox(label="Prediction", interactive=False)
            confidence_output = gr.Textbox(label="Confidence", interactive=False)

    submit_btn.click(
        fn=predict_helmet,
        inputs=[img_input, model_select],   
        outputs=[label_output, confidence_output]
    )

    gr.Markdown(
        """
        ---
        ### ℹ️ Notes
        - Models: **CNN, MobileNetV2, MobileNetV3 Small**
        - Image size: **128 × 128**
        - Binary Classification

        ⚠️ Prediction confidence depends on image quality.
        """
    )

app.launch()
