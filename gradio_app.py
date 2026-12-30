import gradio as gr
from huggingface_hub import hf_hub_download

# The same functions that main.py uses
from utils.image_utils import process_image
from utils.model_utils import load_model, predict_probabilities

# Download the trained weights from the Hugging Face Hub (the first time) and load the model at startup
MODEL_PATH = hf_hub_download(repo_id="avidaldo/cifar-10-fastapi-model", filename="cifar_net.pth")
model = load_model(MODEL_PATH)


def classify(image_path):
    """Return the probability of each class for the uploaded image"""
    return predict_probabilities(model, process_image(image_path))


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="filepath", image_mode=None, label="Image"),  # the file as it was uploaded
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="CIFAR-10 Image Classifier",
    description="Upload an image to classify it into one of the 10 CIFAR-10 categories.",
    flagging_mode="never",
)

if __name__ == "__main__":
    # Start the Gradio server
    demo.launch()
