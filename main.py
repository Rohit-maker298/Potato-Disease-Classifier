# import numpy as np
# import gradio as gr
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing import image

# # Load the trained model (must be in the same folder as this script)
# MODEL_PATH = (r"C:\Users\hp\Desktop\Potato\Potato_disease_Model.keras")
# model = load_model(MODEL_PATH)

# # Class labels — sorted alphabetically, same order used during training
# class_labels = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]


# def predict(img):
#     # img comes in as a PIL Image from Gradio
#     img = img.resize((224, 224))
#     img_array = image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = img_array / 255.0

#     predictions = model.predict(img_array)
#     predicted_index = np.argmax(predictions[0])
#     predicted_class = class_labels[predicted_index]
#     confidence = float(predictions[0][predicted_index]) * 100

#     # Return a label + confidence breakdown for all classes
#     result = {class_labels[i]: float(predictions[0][i]) for i in range(len(class_labels))}
#     return result


# demo = gr.Interface(
#     fn=predict,
#     inputs=gr.Image(type="pil", label="Upload a potato leaf image"),
#     outputs=gr.Label(num_top_classes=3, label="Prediction"),
#     title="Potato Disease Classifier",
#     description="Upload an image of a potato leaf to detect Early Blight, Late Blight, or Healthy.",
# )

# if __name__ == "__main__":
#     demo.launch()



import numpy as np
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# MODEL - UNCHANGED
MODEL_PATH = r"C:\Users\hp\Desktop\Potato\Potato_disease_Model.keras"
model = load_model(MODEL_PATH)

class_labels = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]


# ORIGINAL PREDICTION LOGIC
def predict(img):
    if img is None:
        return {}

    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])

    result = {
        class_labels[i]: float(predictions[0][i])
        for i in range(len(class_labels))
    }

    return result


# PREMIUM FULL WIDTH UI
css = """
/* Upload section text visibility */
#leaf-image,
#leaf-image * {
    color: #e5e7eb !important;
}

#leaf-image .upload-container,
#leaf-image [data-testid="image"] {
    color: #e5e7eb !important;
}

#leaf-image svg {
    color: #e5e7eb !important;
    stroke: #e5e7eb !important;
}

#upload-panel h1,
#upload-panel h2,
#upload-panel h3,
#upload-panel p,
#upload-panel label {
    color: #1f2937 !important;
}

/* Prediction result text visibility */
#result-panel,
#result-panel * {
    color: #1f2937 !important;
}

#result-panel h1,
#result-panel h2,
#result-panel h3,
#result-panel p,
#result-panel label {
    color: #1f2937 !important;
}
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 3% !important;
    background: #f3f7f1 !important;
}

body {
    background: #f3f7f1 !important;
}

#header {
    background: linear-gradient(120deg, #123b29, #247449);
    border-radius: 20px;
    padding: 32px 35px;
    margin: 20px 0 25px 0;
    color: white;
}

#header h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

#header p {
    color: #dceee0;
    font-size: 16px;
}

#upload-panel, #result-panel {
    background: white;
    border: 1px solid #dce8dc;
    border-radius: 18px;
    padding: 22px;
    min-height: 490px;
}

#upload-panel h2, #result-panel h2 {
    color: #174d32;
}

#leaf-image {
    border-radius: 14px;
    overflow: hidden;
}

#analyze {
    background: #187c45 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    min-height: 52px;
}

#clear {
    border-radius: 10px !important;
    min-height: 52px;
}

#result {
    border-radius: 14px;
    background: #f7faf6;
}

.info-card {
    background: white;
    border: 1px solid #dce8dc;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
}

.info-card h3 {
    color: #205a38;
    margin-top: 0;
}

.info-card p {
    color: #627267;
    font-size: 14px;
}

#footer {
    text-align: center;
    color: #718078;
    padding: 24px;
    margin-top: 15px;
}

@media(max-width: 700px) {
    #header h1 {
        font-size: 26px;
    }

    .gradio-container {
        padding: 0 12px !important;
    }
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="green",
        secondary_hue="lime",
        neutral_hue="slate"
    ),
    css=css,
    fill_width=True,
    title="Potato Disease Classifier"
) as demo:

    gr.HTML("""
    <div id="header">
        <h1>🥔 Potato Disease Classifier</h1>
        <p>SMART AGRICULTURE • ARTIFICIAL INTELLIGENCE</p>
        <p>Detect potato leaf diseases using Deep Learning technology.</p>
    </div>
    """)

    with gr.Row(equal_height=True):

        with gr.Column(scale=1, elem_id="upload-panel"):

            gr.Markdown("## 📸 Upload Leaf Image")
            gr.Markdown(
                "Select a clear potato leaf image for AI analysis."
            )

            leaf_input = gr.Image(
                type="pil",
                label="Potato Leaf Image",
                height=340,
                elem_id="leaf-image"
            )

            with gr.Row():
                analyze_btn = gr.Button(
                    "🔍 Analyze Image",
                    variant="primary",
                    elem_id="analyze"
                )

                clear_btn = gr.Button(
                    "↻ Reset",
                    elem_id="clear"
                )

        with gr.Column(scale=1, elem_id="result-panel"):

            gr.Markdown("## 🧠 AI Analysis Result")

            gr.Markdown(
                "Your prediction and class confidence will appear here."
            )

            prediction = gr.Label(
                num_top_classes=3,
                label="Disease Prediction",
                elem_id="result"
            )

            gr.Markdown("### 📊 Detection Categories")

            gr.Markdown("""
            🟠 **Early Blight**

            🔴 **Late Blight**

            🟢 **Healthy Leaf**
            """)

    gr.Markdown("## 🌿 About Detection")

    with gr.Row():

        gr.HTML("""
        <div class="info-card">
            <h3>🟠 Early Blight</h3>
            <p>One of the common diseases affecting potato leaves.</p>
        </div>
        """)

        gr.HTML("""
        <div class="info-card">
            <h3>🔴 Late Blight</h3>
            <p>A serious potato plant disease requiring attention.</p>
        </div>
        """)

        gr.HTML("""
        <div class="info-card">
            <h3>🟢 Healthy</h3>
            <p>The model classifies the uploaded leaf as healthy.</p>
        </div>
        """)

    gr.HTML("""
    <div id="footer">
        <h3> Potato Disease Classifier</h3>
        <p>Powered by TensorFlow & Deep Learning</p>
        <p>Academic AI/ML Project</p>
    </div>
    """)

    analyze_btn.click(
        fn=predict,
        inputs=leaf_input,
        outputs=prediction
    )

    clear_btn.click(
        fn=lambda: (None, {}),
        inputs=None,
        outputs=[leaf_input, prediction]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )
