import requests
import json
import os

class PlantDiseaseApiClient:
    def __init__(self, base_url=None):
        if base_url is None:
            ipv6_address = "2804:d45:bf0c:7d00:548e:2ab1:98a0:5fb7"
            base_url = f"http://[{ipv6_address}]:5000"
        
        self.base_url = base_url
        self.supported_plants = []
        print(f"Conectando ao servidor: {self.base_url}")
        self.fetch_supported_plants()
    
    def fetch_supported_plants(self):
        try:
            response = requests.get(f"{self.base_url}/api/plants", timeout=10)
            if response.status_code == 200:
                data = response.json()
                self.supported_plants = data.get("plants", [])
                print(f"Conectado! Plantas suportadas: {len(self.supported_plants)}")
            else:
                print(f"Erro ao buscar plantas: {response.status_code}")
        except Exception as e:
            print(f"Erro de conexão: {str(e)}")
            print("Verifique se o servidor está rodando e o IPv6 está correto")
    
    def predict_disease(self, plant_type, image_path):
        if not os.path.exists(image_path):
            return {"error": "Image file not found"}
        
        if plant_type not in self.supported_plants:
            return {"error": f"Plant type '{plant_type}' not supported"}
        
        try:
            with open(image_path, 'rb') as img_file:
                files = {'image': (os.path.basename(image_path), img_file, 'image/jpeg')}
                data = {'plant': plant_type}
                
                response = requests.post(
                    f"{self.base_url}/api/predict",
                    files=files,
                    data=data
                )
                
                if response.status_code == 200:
                    return response.json()
                else:
                    return {"error": f"Server returned status code {response.status_code}", "details": response.text}
        
        except Exception as e:
            return {"error": f"Error sending request: {str(e)}"}
    
    def predict_multiple_diseases(self, plant_type, image_paths):
        if plant_type not in self.supported_plants:
            return {"error": f"Plant type '{plant_type}' not supported"}
        
        valid_paths = [path for path in image_paths if os.path.exists(path)]
        if not valid_paths:
            return {"error": "No valid image files found"}
        
        try:
            files = []
            for image_path in valid_paths:
                files.append(('images', (os.path.basename(image_path), open(image_path, 'rb'), 'image/jpeg')))
            
            data = {'plant': plant_type}
            
            response = requests.post(
                f"{self.base_url}/api/predict-multiple",
                files=files,
                data=data
            )
            
            for _, (_, file_handle, _) in files:
                file_handle.close()
            
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"Server returned status code {response.status_code}", "details": response.text}
        
        except Exception as e:
            return {"error": f"Error sending request: {str(e)}"}
    
    def contribute_image(self, plant_type, image_path, disease=None):
        if not os.path.exists(image_path):
            return {"error": "Image file not found"}
        
        try:
            with open(image_path, 'rb') as img_file:
                files = {'image': (os.path.basename(image_path), img_file, 'image/jpeg')}
                data = {'plant': plant_type}
                
                if disease:
                    data['disease'] = disease
                
                response = requests.post(
                    f"{self.base_url}/api/contribute",
                    files=files,
                    data=data
                )
                
                if response.status_code == 200:
                    return response.json()
                else:
                    return {"error": f"Server returned status code {response.status_code}", "details": response.text}
        
        except Exception as e:
            return {"error": f"Error sending request: {str(e)}"}