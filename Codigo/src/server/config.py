import os

class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_FOLDER = os.path.join(BASE_DIR, '../../server_data/uploads')
    CONTRIBUTIONS_FOLDER = os.path.join(BASE_DIR, '../../server_data/contributions')
    ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp'}
    MODEL_PATH = os.path.join(BASE_DIR, '../../models')
    NUM_PROCESSES = 4
    IMAGE_SIZE = (400, 400) 
    
    SERVER_HOST = "::1"
    SERVER_PORT = 5000
    USE_IPV6 = True
    
    SUPPORTED_PLANTS = [
        'Apple', 'Beans', 'Cherry', 'Citrus', 'Coffee', 'Corn', 
        'Grape', 'Lemon', 'Peach', 'PepperBell', 'Potato', 'Rice', 
        'Soybean', 'Strawberry', 'Sugarcane', 'Tomato'
    ]

    @staticmethod
    def is_allowed_file(filename):
        return '.' in filename and filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS
