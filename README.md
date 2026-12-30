---
title: CIFAR-10 FastAPI Classifier
emoji: 🖼️
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# CIFAR-10 Image Classifier (FastAPI and Gradio)

A simple FastAPI application for classifying images into CIFAR-10 categories using a PyTorch CNN model, and the same classifier with a Gradio page.

## Overview

This project demonstrates how to deploy a machine learning model (specifically a CNN for image classification) as a web application. It allows users to upload images through a web interface and get predictions from the model.

The model has two interfaces, [compared below](#one-model-two-interfaces): a page written by hand, which FastAPI serves, and a page that Gradio builds from a few lines of Python.

## Project Structure

The project follows a clean, simple structure for educational purposes:

```
├── main.py                  # Main application file with the routes
├── gradio_app.py            # The same classifier with a Gradio page
├── models/                  # Model definition
│   └── cnn_model.py         # CNN model architecture
├── templates/               # HTML templates
│   └── form.html            # Upload form template
├── static/                  # Static files
│   ├── css/
│   │   └── style.css        # CSS styles
│   └── js/
│       └── script.js        # JavaScript for image preview
├── utils/                   # Utility functions
│   ├── image_utils.py       # Image processing utilities
│   └── model_utils.py       # Model loading and prediction utilities
├── requirements.txt         # Project dependencies
├── requirements-gradio.txt  # The same, plus Gradio
└── Dockerfile               # Container that the Hugging Face Space runs
```

## Features

- Simple web interface for uploading images
- Image preview before submission
- Image classification into one of the CIFAR-10 categories:
  - airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- Server-side rendering of results with confidence score

## Key Components

1. **FastAPI Application**: Handles HTTP requests and serves the web interface
2. **CNN Model**: A convolutional neural network trained on the CIFAR-10 dataset
3. **Image Processing**: Utilities to preprocess images for prediction
4. **Web Interface**: Simple HTML form for image upload and viewing results
5. **Gradio Page**: The same model with an interface declared in Python, without HTML

## How It Works

1. The user uploads an image through the web interface
2. The image is preprocessed (resized to 32x32, normalized, etc.)
3. The preprocessed image is fed into the CNN model
4. The model predicts the most likely class
5. The prediction and confidence score are shown on the same page

## Getting Started

### Prerequisites

- Python 3.11 or higher
- pip (Python package manager)

### Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   cd cifar-10-fastapi
   ```

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

### Running the Application

Run the application using:

```
python main.py
```

The first time, it downloads the trained weights from the [Hugging Face Hub](https://huggingface.co/avidaldo/cifar-10-fastapi-model). The application will then be available at http://localhost:8000

### Using the Application

- Open your browser and go to http://localhost:8000
- Upload an image using the form
- The application will process the image and display the predicted class and confidence score

### Running the Gradio Version

It needs one more library, Gradio:

```
pip install -r requirements-gradio.txt
python gradio_app.py
```

The page will be available at http://localhost:7860

## Understanding the Code

### Separation of Concerns

The project follows good software engineering practices with a clean separation of concerns:

- **HTML (templates/form.html)**: Structure of the web interface
- **CSS (static/css/style.css)**: Styling of the web interface
- **JavaScript (static/js/script.js)**: Client-side interactivity (image preview)
- **Python (main.py)**: Application logic and routes
- **Python (utils/)**: Reusable utility functions
- **Python (models/)**: Model definition

### Implementation Details

- **main.py**: Sets up FastAPI application, routes, and serves the web interface.
- **gradio_app.py**: Declares the Gradio page and connects it to the model.
- **utils/image_utils.py**: Contains functions for processing images for the model.
- **utils/model_utils.py**: Handles model loading and prediction functions.
- **models/cnn_model.py**: Defines the CNN architecture used for classification.

### One Model, Two Interfaces

Both interfaces call the same functions of `utils/`, so they give the same probabilities for an image. What changes is how each page is made:

| | FastAPI (`main.py`) | Gradio (`gradio_app.py`) |
| --- | --- | --- |
| Page | Written by hand, in HTML, CSS and JavaScript | Built by Gradio from components declared in Python |
| Routes | Written in the code: `@app.get("/")` and `@app.post("/predict/")` | Created by `gr.Interface` |
| Uploaded image | Not stored: the page carries it back to the browser | Saved in a temporary folder on the server |
| Result | The most likely class and its confidence | The three most likely classes, with a bar for each one |
| On a Hugging Face Space | The Docker SDK, which builds the `Dockerfile` | The Gradio SDK, which needs no `Dockerfile` |

The Gradio page takes about 30 lines of Python. The page written by hand takes about 240, counting its HTML, CSS and JavaScript, and gives full control over its design and its routes.

### A deployment to try

An earlier version of the application runs in a [Hugging Face Space](https://huggingface.co/spaces/avidaldo/cifar-10-fastapi).
