import torch
import torch.nn.functional as F
import os
from models.cnn_model import ImprovedCNN

# List of CIFAR-10 classes
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck']

def load_model(model_path):
    """
    Load a pre-trained PyTorch model.
    
    Args:
        model_path (str): Path to the saved model file
        
    Returns:
        torch.nn.Module: The loaded model in evaluation mode
    """
    # Create a new model instance
    model = ImprovedCNN()
    
    # Check if the model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Load the state dictionary
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    
    # Set the model to evaluation mode
    model.eval()
    
    return model


def predict_probabilities(model, image_tensor):
    """
    Calculate the probability that the model gives to each class.
    
    Args:
        model (torch.nn.Module): The trained model
        image_tensor (torch.Tensor): Processed image tensor
        
    Returns:
        dict: Probability of each class, by its name
    """
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)[0]
    
    return dict(zip(CLASSES, probs.tolist()))


def predict_image(model, image_tensor):
    """
    Make a prediction on a processed image tensor.
    
    Args:
        model (torch.nn.Module): The trained model
        image_tensor (torch.Tensor): Processed image tensor
        
    Returns:
        dict: Dictionary containing prediction class and confidence
    """
    probs = predict_probabilities(model, image_tensor)
    prediction = max(probs, key=probs.get)
    
    return {
        "prediction": prediction,
        "confidence": round(probs[prediction] * 100, 2)
    }
