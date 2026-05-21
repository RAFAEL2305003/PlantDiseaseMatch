import io
import torch
import numpy as np
from PIL import Image
from config import Config
from torchvision import transforms
from models.model_loader import load_model
from services.thread_pool_service import get_thread_pool
from concurrent.futures import as_completed
import traceback

def process_image(image_file):
    try:
        image_file.seek(0)
        image_bytes = image_file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize(Config.IMAGE_SIZE),
            transforms.ToTensor(),
        ])
        
        processed_image = transform(image)
        return processed_image
    except Exception as e:
        raise Exception(f"Error processing image: {str(e)}")

def predict_with_tensor(plant, image_tensor):
    try:
        model, classes = load_model(plant)
        
        with torch.inference_mode():
            model.eval()
            outputs = model(image_tensor.unsqueeze(0))
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        return {
            "disease": classes[predicted.item()],
            "confidence": confidence.item()
        }
    except Exception as e:
        raise Exception(f"Error during prediction: {str(e)}")

def predict_disease(plant, image_file):
    try:
        processed_image = process_image(image_file)
        result = predict_with_tensor(plant, processed_image)
        return result
    except Exception as e:
        raise Exception(f"Error predicting disease: {str(e)}")

def predict_single_image_safe(plant, image_data, filename):
    try:
        if not Config.is_allowed_file(filename):
            return {
                "filename": filename,
                "error": f"Invalid file format. Supported: {list(Config.ALLOWED_EXTENSIONS)}",
                "status": "error"
            }
        
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize(Config.IMAGE_SIZE),
            transforms.ToTensor(),
        ])
        
        processed_image = transform(image)
        
        model, classes = load_model(plant)
        
        with torch.inference_mode():
            model.eval()
            outputs = model(processed_image.unsqueeze(0))
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        return {
            "filename": filename,
            "disease": classes[predicted.item()],
            "confidence": round(confidence.item() * 100, 2),
            "status": "success"
        }
        
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error processing {filename}: {error_trace}")
        return {
            "filename": filename,
            "error": str(e),
            "status": "error"
        }

def predict_multiple_diseases(plant, image_files):
    results = []
    
    image_data_list = []
    
    for image_file in image_files:
        if image_file and image_file.filename:
            try:
                image_file.seek(0) 
                image_data = image_file.read()
                image_data_list.append({
                    'data': image_data,
                    'filename': image_file.filename
                })
            except Exception as e:
                results.append({
                    "filename": image_file.filename,
                    "error": f"Failed to read image: {str(e)}",
                    "status": "error"
                })
    
    if not image_data_list:
        return results
    
    pool = get_thread_pool()
    
    future_to_filename = {}
    
    for image_info in image_data_list:
        future = pool.submit(
            predict_single_image_safe, 
            plant, 
            image_info['data'], 
            image_info['filename']
        )
        future_to_filename[future] = image_info['filename']
    
    for future in as_completed(future_to_filename):
        try:
            result = future.result(timeout=30)
            results.append(result)
        except Exception as e:
            filename = future_to_filename[future]
            error_trace = traceback.format_exc()
            print(f"Future failed for {filename}: {error_trace}")
            results.append({
                "filename": filename,
                "error": f"Processing failed: {str(e)}",
                "status": "error"
            })
    
    return results