import os
import io
import uuid
import pandas as pd
from PIL import Image
from config import Config
from services.thread_pool_service import get_thread_pool

def _save_contribution_task(plant, disease, image_data):
    try:
        image_id = str(uuid.uuid4())
        
        plant_dir = os.path.join(Config.CONTRIBUTIONS_FOLDER, plant)
        os.makedirs(plant_dir, exist_ok=True)
        
        image_path = os.path.join(plant_dir, f"{image_id}.png")
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        image.save(image_path, 'PNG')
        
        csv_path = os.path.join(plant_dir, "metadata.csv")
        
        new_entry = pd.DataFrame([[image_id, disease]], columns=['image_id', 'disease'])
        
        lock_path = csv_path + '.lock'
        
        import time
        retry_count = 0
        while os.path.exists(lock_path) and retry_count < 10:
            time.sleep(0.1)
            retry_count += 1
        
        try:
            with open(lock_path, 'w') as lock_file:
                lock_file.write('locked')
            
            new_entry.to_csv(csv_path, mode='a', header=not os.path.isfile(csv_path), index=False)
            
        finally:
            if os.path.exists(lock_path):
                os.remove(lock_path)
        
        return image_id
        
    except Exception as e:
        raise Exception(f"Error saving contribution: {str(e)}")

def save_contribution(plant, disease, image_file):
    try:
        image_file.seek(0)
        image_data = image_file.read()
        
        pool = get_thread_pool()
        future = pool.submit(_save_contribution_task, plant, disease, image_data)
        
        return future.result(timeout=10)
        
    except Exception as e:
        raise Exception(f"Failed to save contribution: {str(e)}")