from flask import Blueprint, request, jsonify
from services.prediction_service import predict_disease, predict_multiple_diseases
from services.database_service import save_contribution
from config import Config
import traceback

api = Blueprint('api', __name__)

@api.route('/plants', methods=['GET'])
def get_plants():
    return jsonify({"plants": Config.SUPPORTED_PLANTS})

@api.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400
        
        if 'plant' not in request.form:
            return jsonify({"error": "Plant type not specified"}), 400
        
        plant = request.form['plant']
        if plant not in Config.SUPPORTED_PLANTS:
            return jsonify({"error": f"Plant '{plant}' not supported. Available plants: {Config.SUPPORTED_PLANTS}"}), 400
        
        image_file = request.files['image']
        if not image_file.filename:
            return jsonify({"error": "No image file selected"}), 400
            
        if not Config.is_allowed_file(image_file.filename):
            return jsonify({"error": f"Invalid image format. Supported formats: {list(Config.ALLOWED_EXTENSIONS)}"}), 400
        
        result = predict_disease(plant, image_file)
        
        return jsonify({
            "plant": plant,
            "disease": result["disease"],
            "confidence": round(result["confidence"] * 100, 2)
        })
    
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error in predict endpoint: {error_trace}")
        return jsonify({"error": str(e)}), 500

@api.route('/predict-multiple', methods=['POST'])
def predict_multiple():
    try:
        if 'images' not in request.files:
            return jsonify({"error": "No images provided"}), 400
        
        if 'plant' not in request.form:
            return jsonify({"error": "Plant type not specified"}), 400
        
        plant = request.form['plant']
        if plant not in Config.SUPPORTED_PLANTS:
            return jsonify({"error": f"Plant '{plant}' not supported. Available plants: {Config.SUPPORTED_PLANTS}"}), 400
        
        image_files = request.files.getlist('images')
        
        valid_files = [f for f in image_files if f.filename]
        
        if not valid_files:
            return jsonify({"error": "No valid images provided"}), 400
        
        print(f"Processing {len(valid_files)} images for plant: {plant}")
        
        results = predict_multiple_diseases(plant, valid_files)
        
        successful_count = len([r for r in results if r.get('status') == 'success'])
        
        return jsonify({
            "plant": plant,
            "results": results,
            "total_processed": len(results),
            "successful": successful_count,
            "failed": len(results) - successful_count
        })
    
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error in predict_multiple endpoint: {error_trace}")
        return jsonify({"error": str(e)}), 500

@api.route('/contribute', methods=['POST'])
def contribute():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400
            
        if 'plant' not in request.form:
            return jsonify({"error": "Plant type not specified"}), 400
        
        plant = request.form['plant']
        disease = request.form.get('disease', None)
        
        image_file = request.files['image']
        if not image_file.filename:
            return jsonify({"error": "No image file selected"}), 400
            
        if not Config.is_allowed_file(image_file.filename):
            return jsonify({"error": f"Invalid image format. Supported formats: {list(Config.ALLOWED_EXTENSIONS)}"}), 400
        
        image_id = save_contribution(plant, disease, image_file)
        
        return jsonify({
            "success": True,
            "message": "Thank you for your contribution!",
            "image_id": image_id
        })
        
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error in contribute endpoint: {error_trace}")
        return jsonify({"error": str(e)}), 500