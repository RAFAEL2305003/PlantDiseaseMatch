import os
import platform
import atexit
from waitress import serve
from flask import Flask
from routes.api import api
from config import Config
from services.thread_pool_service import shutdown_thread_pool

def create_app():
    app = Flask(__name__)
    
    app.register_blueprint(api, url_prefix='/api')
    
    @app.route('/')
    def index():
        return "Welcome to the Plant Disease Identification API. Use the /api endpoint to interact with the service."
    
    atexit.register(shutdown_thread_pool)
        
    for directory in [
        Config.UPLOAD_FOLDER,
        Config.CONTRIBUTIONS_FOLDER
    ]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            
    return app

app = create_app()

def get_server_info():
    if Config.USE_IPV6 and Config.SERVER_HOST:
        return f"http://[{Config.SERVER_HOST}]:{Config.SERVER_PORT}"
    else:
        return f"http://{Config.SERVER_HOST}:{Config.SERVER_PORT}"

if __name__ == '__main__':
    try:
        server_url = get_server_info()
        print(f"Servidor iniciando em: {server_url}")
        print(f"Endereço IPv6: {Config.SERVER_HOST}")
        print(f"Porta: {Config.SERVER_PORT}")
        print(f"Acesse: {server_url}")
        
        if platform.system() == 'Windows':
            if Config.USE_IPV6:
                serve(app, host=Config.SERVER_HOST, port=Config.SERVER_PORT, threads=Config.NUM_PROCESSES, ipv6=True)
            else:
                serve(app, host=Config.SERVER_HOST, port=Config.SERVER_PORT, threads=Config.NUM_PROCESSES)
        else:
            app.run(host=Config.SERVER_HOST, port=Config.SERVER_PORT, threaded=True)
    finally:
        shutdown_thread_pool()