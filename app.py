
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from image_quality_checker import assess_image_quality

# ---------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Explainable AI Medical Screening",
    page_icon="👁️",
    layout="wide"
)

st.title("Explainable AI-Based Medical Image Screening")

st.write(
    "Retinal Image Analysis using MobileNetV2 and Grad-CAM"
)

st.warning(
    "Research prototype only. This application is not a "
    "clinically validated diagnostic tool."
)

# ---------------------------------------
# 2. LOAD TRAINED MODEL
# ---------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "results/fine_tuned_mobilenetv2.keras"
    )

model = load_model()

# ---------------------------------------
# 3. LOAD MOBILENETV2 GRAD-CAM MODEL
# ---------------------------------------

base_model = model.get_layer("mobilenetv2_1.00_224")

grad_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=[
        base_model.get_layer("out_relu").output,
        base_model.output
    ]
)

# ---------------------------------------
# 4. GRAD-CAM FUNCTION
# ---------------------------------------

def generate_gradcam(image_array):

    input_image = np.expand_dims(
        image_array.astype(np.float32),
        axis=0
    )

    rescaled_image = model.get_layer("rescaling")(
        input_image
    )

    with tf.GradientTape() as tape:

        conv_outputs, pooled_outputs = grad_model(
            rescaled_image,
            training=False
        )

        predictions = model.get_layer("dense")(
            model.get_layer("dropout")(
                pooled_outputs,
                training=False
            )
        )

        predicted_grade = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_grade]

    grads = tape.gradient(class_score, conv_outputs)

    weights = tf.reduce_mean(grads, axis=(1, 2))

    cam = tf.reduce_sum(
        weights[:, tf.newaxis, tf.newaxis, :] * conv_outputs,
        axis=-1
    )

    heatmap = tf.maximum(cam[0], 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (224, 224)
    ).numpy().squeeze()

    return int(predicted_grade), predictions.numpy()[0], heatmap

# ---------------------------------------
# 5. IMAGE UPLOAD
# ---------------------------------------

uploaded_file = st.file_uploader(
    "Upload a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------------
# 6. IMAGE ANALYSIS
# ---------------------------------------

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    # Preserve original resolution for quality assessment
    original_array = np.array(original_image)

    # Resize image for model prediction
    model_image = original_image.resize((224, 224))

    image_array = np.array(model_image)

    st.subheader("Uploaded Retinal Image")

    st.image(original_image, width=400)

    if st.button("Analyze Image"):

        with st.spinner("Analyzing retinal image..."):

            # IMAGE QUALITY ASSESSMENT
            quality_result = assess_image_quality(original_array)

            # MODEL PREDICTION
            predicted_grade, probabilities, heatmap = (
                generate_gradcam(image_array)
            )

        st.success("Analysis completed!")

        # ---------------------------------------
        # 7. IMAGE QUALITY RESULTS
        # ---------------------------------------

        st.subheader("Image Quality Assessment")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Brightness",
            quality_result["brightness"]
        )

        col2.metric(
            "Contrast",
            quality_result["contrast"]
        )

        col3.metric(
            "Sharpness",
            quality_result["sharpness"]
        )

        if quality_result["issues"]:

            st.warning(
                "Image quality needs review."
            )

            for issue in quality_result["issues"]:
                st.write("•", issue)

        else:

            st.success(
                "No major image quality flags detected."
            )

        st.caption(
            "These are heuristic image-quality checks, "
            "not clinical image-quality certification."
        )

        # ---------------------------------------
        # 8. PREDICTION RESULT
        # ---------------------------------------

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Diagnosis Grade",
            f"Grade {predicted_grade}"
        )

        grade_descriptions = {
            0: "No diabetic retinopathy detected by the model",
            1: "Mild diabetic retinopathy",
            2: "Moderate diabetic retinopathy",
            3: "Severe diabetic retinopathy",
            4: "Proliferative diabetic retinopathy"
        }

        st.write(grade_descriptions[predicted_grade])

        st.caption(
            "This is a model prediction, not a medical diagnosis."
        )

        # ---------------------------------------
        # 9. CLASS PROBABILITIES
        # ---------------------------------------

        st.subheader("Class Probabilities")

        for grade, probability in enumerate(probabilities):

            st.write(
                f"Grade {grade}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))

        # ---------------------------------------
        # 10. GRAD-CAM VISUALIZATION
        # ---------------------------------------

        st.subheader("Explainable AI Visualization")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image_array,
                caption="Original Retinal Image",
                use_container_width=True
            )

        with col2:

            st.image(
                heatmap,
                caption="Grad-CAM Heatmap",
                clamp=True,
                use_container_width=True
            )

        # Overlay
        fig, ax = plt.subplots(figsize=(7, 7))

        ax.imshow(image_array)
        ax.imshow(heatmap, cmap="jet", alpha=0.4)
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "Grad-CAM highlights image regions that influence "
            "the model's prediction. Highlighted regions are "
            "not confirmed disease locations."
        )
