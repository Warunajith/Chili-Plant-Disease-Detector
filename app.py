# Import required modules at the top
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.xception import preprocess_input
from PIL import Image
import io
import os
import sys

# Enable TensorFlow compatibility options
os.environ['TF_KERAS'] = '1'  # Force using tf.keras
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TensorFlow logging

# Set page configuration
st.set_page_config(
    page_title="Chili Plant Disease Detector",
    page_icon="🌶️",
    layout="wide"
)

# App title and description
st.title("🌶️ Chili Plant Disease Detector")
st.markdown("""
Upload a photo of your chili plant, and our AI will analyze it for diseases.
The model can identify: Healthy plants, Leaf Curl, Leaf Spot, Whitefly infestation, and Yellowish leaves.
""")

# Function to load the model
@st.cache_resource
def load_model():
    model_path = 'model/testChiliMNV2.h5'
    try:
        # Register custom objects to handle compatibility issues
        from tensorflow.keras.layers import DepthwiseConv2D
        from tensorflow.keras.utils import custom_object_scope
        
        # Custom DepthwiseConv2D to handle 'groups' parameter
        class CustomDepthwiseConv2D(DepthwiseConv2D):
            def __init__(self, *args, groups=1, **kwargs):
                # Simply ignore the groups parameter
                super(CustomDepthwiseConv2D, self).__init__(*args, **kwargs)
        
        # Load the model with the custom object scope
        with custom_object_scope({'DepthwiseConv2D': CustomDepthwiseConv2D}):
            model = tf.keras.models.load_model(model_path)
            return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Define the class labels
class_labels = ["Healthy", "Leaf Curl", "Leaf Spot", "Whitefly", "Yellowish"]

# Function to preprocess and predict on an uploaded image
def preprocess_and_predict(image, model):
    # Preprocess the image
    img = image.resize((150, 150))
    x = np.array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    images = np.vstack([x])

    # Make the prediction
    with st.spinner('Analyzing image...'):
        prediction = model.predict(images)[0]
    
    # Get results
    predicted_class = np.argmax(prediction)
    class_label = class_labels[predicted_class]
    confidence = float(prediction[predicted_class])
    
    return img, class_label, confidence, prediction

# Alternative model loading approach if the first one fails
def load_model_alternative():
    model_path = 'model/testChiliMNV2.h5'
    try:
        # Try loading with TF 2.x compatibility mode
        model = tf.keras.models.load_model(
            model_path, 
            compile=False,  # Don't compile the model to avoid optimizer issues
            custom_objects=None,
            options=tf.saved_model.LoadOptions(experimental_io_device='/job:localhost')
        )
        return model
    except Exception as e:
        st.error(f"Alternative model loading also failed: {e}")
        return None

# Load the model
model = load_model()

# If first method fails, try alternative
if model is None:
    st.warning("Trying alternative model loading method...")
    model = load_model_alternative()

# Create two columns for layout
col1, col2 = st.columns([1, 1])

# File uploader in the first column
with col1:
    uploaded_file = st.file_uploader("Choose a chili plant image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

# Results in the second column
with col2:
    if uploaded_file is not None and model is not None:
        # Process the image and get predictions
        img, class_label, confidence, all_predictions = preprocess_and_predict(image, model)
        
        # Display the prediction result
        st.header("Diagnosis Results:")
        
        # Show prediction with color-coded box based on diagnosis
        if class_label == "Healthy":
            st.success(f"**Diagnosis:** {class_label}")
        else:
            st.error(f"**Diagnosis:** {class_label}")
        
        # Show confidence score
        st.metric("Confidence Score", f"{confidence:.2%}")
        
        # Display visualization of prediction results using Streamlit's native components
        st.subheader("Prediction Confidence for All Classes")
        
        # Convert predictions to a format suitable for Streamlit
        chart_data = []
        for i, label in enumerate(class_labels):
            chart_data.append({"Disease": label, "Confidence": float(all_predictions[i])})
            
        # Use Streamlit's native chart
        st.bar_chart(
            data=chart_data,
            x="Disease", 
            y="Confidence", 
            use_container_width=True
        )
        
        # Display detailed results in a more structured way
        st.subheader("Detailed Results")
        
        # Create two columns for the detailed results
        result_col1, result_col2 = st.columns(2)
        with result_col1:
            st.markdown("**Disease**")
            for label in class_labels:
                if label == class_label:
                    st.markdown(f"**{label}** ←")
                else:
                    st.text(label)
                    
        with result_col2:
            st.markdown("**Confidence**")
            for i, label in enumerate(class_labels):
                confidence_pct = f"{all_predictions[i]:.2%}"
                if label == class_label:
                    st.markdown(f"**{confidence_pct}**")
                else:
                    st.text(confidence_pct)
        
        # Display treatment recommendations based on diagnosis
        if class_label != "Healthy":
            st.subheader("Recommended Treatment:")
            if class_label == "Leaf Curl":
                st.write("""
                - **Cause:** Typically caused by viruses or mites
                - **Treatment:** 
                    1. Remove and destroy affected leaves
                    2. Apply insecticidal soap to control mites
                    3. Use neem oil spray as a natural remedy
                    4. Ensure proper watering and fertilization
                """)
            elif class_label == "Leaf Spot":
                st.write("""
                - **Cause:** Fungal or bacterial infection
                - **Treatment:** 
                    1. Remove infected leaves and destroy them
                    2. Apply copper-based fungicide
                    3. Improve air circulation around plants
                    4. Avoid overhead watering
                """)
            elif class_label == "Whitefly":
                st.write("""
                - **Cause:** Whitefly infestation
                - **Treatment:** 
                    1. Use yellow sticky traps to catch adults
                    2. Apply insecticidal soap or neem oil
                    3. Introduce natural predators like ladybugs
                    4. Remove heavily infested leaves
                """)
            elif class_label == "Yellowish":
                st.write("""
                - **Cause:** Usually nutritional deficiency or overwatering
                - **Treatment:** 
                    1. Check soil pH and adjust if necessary
                    2. Add appropriate fertilizer (likely nitrogen)
                    3. Ensure proper drainage
                    4. Follow a regular feeding schedule
                """)
        else:
            st.success("Your chili plant appears healthy! Continue with regular care.")

# Add information about the model
st.sidebar.header("About")
st.sidebar.info("""
This application uses a TensorFlow deep learning model to identify common diseases 
in chili plants from images. The model was trained on a dataset of chili plant images 
showing various disease symptoms.

For best results:
- Take clear, well-lit photos
- Focus on the affected areas
- Include some healthy tissue for comparison
""")

# Instructions in the sidebar
st.sidebar.header("How to Use")
st.sidebar.markdown("""
1. Upload a photo of your chili plant using the file uploader
2. Wait for the analysis to complete
3. View the diagnosis and recommended treatment
4. For new images, simply upload another photo
""")

# Disclaimer
st.sidebar.header("Disclaimer")
st.sidebar.warning("""
This tool provides an automated assessment and should not replace professional 
agricultural advice. Accuracy may vary depending on image quality and disease presentation.
""")

# Add a simple model-free testing option
def add_test_interface():
    st.header("⚠️ Model Loading Issues")
    st.warning("""
    The AI model could not be loaded due to compatibility issues. 
    
    You can:
    1. Try using a different version of TensorFlow that matches the model's original training environment
    2. Try the test interface below to see how the app would work with mock predictions
    """)
    
    st.subheader("Test Interface")
    
    # Create a test prediction function
    def test_predict():
        # Generate mock predictions - randomly select a disease
        import random
        pred_index = random.randint(0, len(class_labels)-1)
        mock_predictions = np.zeros(len(class_labels))
        mock_predictions[pred_index] = random.uniform(0.7, 0.95)  # Main prediction
        
        # Distribute remaining probability
        remaining = 1.0 - mock_predictions[pred_index]
        for i in range(len(mock_predictions)):
            if i != pred_index:
                mock_predictions[i] = remaining / (len(mock_predictions) - 1)
        
        return class_labels[pred_index], float(mock_predictions[pred_index]), mock_predictions
    
    if st.button("Generate Test Prediction"):
        class_label, confidence, all_predictions = test_predict()
        
        # Show mock results
        if class_label == "Healthy":
            st.success(f"**Test Diagnosis:** {class_label}")
        else:
            st.error(f"**Test Diagnosis:** {class_label}")
        
        st.metric("Mock Confidence Score", f"{confidence:.2%}")
        
        # Display mock visualization
        chart_data = []
        for i, label in enumerate(class_labels):
            chart_data.append({"Disease": label, "Confidence": float(all_predictions[i])})
            
        st.bar_chart(
            data=chart_data,
            x="Disease", 
            y="Confidence", 
            use_container_width=True
        )
        
        st.info("This is a mock prediction for demonstration purposes. The actual model is not being used.")

# Execute the app if this script is run directly
if __name__ == "__main__":
    if not model:
        st.error("Model could not be loaded. This may be due to TensorFlow version incompatibility.")
        st.info("Please ensure you're using the same TensorFlow version that was used to train the model.")
        st.code("pip list | grep tensorflow", language="bash")
        
        # Add model information input
        st.subheader("Model Information")
        st.text_input("Enter the path to your model file:", value="model/testChiliMNV2.h5")
        tf_version = st.text_input("What TensorFlow version was used to train the model?", value="")
        
        # Show test interface
        add_test_interface()
        
        # Show TensorFlow info
        st.subheader("Your TensorFlow Information")
        st.text(f"TensorFlow version: {tf.__version__}")
        st.text(f"Python version: {sys.version}")
        
        # Suggestion for next steps
        st.subheader("Suggested Solutions")
        st.markdown("""
        1. **Match TensorFlow versions**: Try installing the same TensorFlow version used to train the model
        2. **Convert the model**: Use TensorFlow's model conversion tools to update the model format
        3. **Re-train the model**: If you have access to the training data, re-train with current TensorFlow
        4. **Use MobileNetV2 directly**: Implement the prediction using the base MobileNetV2 model from Keras
        """)

