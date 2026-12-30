from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download
import base64
import uvicorn

# Import the model and utils
from utils.image_utils import process_image
from utils.model_utils import predict_image, load_model

# Create FastAPI app
app = FastAPI(
    title="CIFAR-10 Image Classifier",
    description="A simple web application for classifying images into CIFAR-10 categories",
    version="1.0.0"
)

# Set up templates
templates = Jinja2Templates(directory="templates")

# Mount static files directory
app.mount("/static", StaticFiles(directory="static"), name="static")

# Download the trained weights from the Hugging Face Hub (the first time) and load the model at startup
MODEL_PATH = hf_hub_download(repo_id="avidaldo/cifar-10-fastapi-model", filename="cifar_net.pth")
model = load_model(MODEL_PATH)


# ******************************************************
# Define routes
# ******************************************************



@app.get("/", response_class=HTMLResponse)
async def get_form(request: Request):
    """Serve the main page with the upload form"""
    return templates.TemplateResponse(request, "form.html")



@app.post("/predict/")
def predict(request: Request, file: UploadFile = File(...)):
    """Process an uploaded image and return the prediction"""
    # A plain `def`: FastAPI runs it in another thread, so the server keeps answering while the model works
    image_bytes = file.file.read()
    
    # Process the image for prediction
    image_tensor = process_image(image_bytes)
    
    # Make prediction
    result = predict_image(model, image_tensor)
    
    # Add filename to result
    result["filename"] = file.filename
    
    # The page carries the image itself, as a data: URL, so the server doesn't store what people upload
    image_url = f"data:{file.content_type};base64,{base64.b64encode(image_bytes).decode()}"
    return templates.TemplateResponse(request, "form.html", {"result": result, "image_url": image_url})

if __name__ == "__main__":
    # Start the FastAPI application
    uvicorn.run(app, host="0.0.0.0", port=8000) 