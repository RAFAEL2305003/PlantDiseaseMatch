from PIL import Image, ImageTk
import os

def get_image_preview(image_path, preview_width=300, preview_height=300):
    try:
        if not os.path.exists(image_path):
            return None
            
        img = Image.open(image_path)
        
        width, height = img.size
        aspect_ratio = width / height
        
        if width > height:
            new_width = preview_width
            new_height = int(new_width / aspect_ratio)
        else:
            new_height = preview_height
            new_width = int(new_height * aspect_ratio)
            
        if new_width > preview_width:
            new_width = preview_width
            new_height = int(new_width / aspect_ratio)
        if new_height > preview_height:
            new_height = preview_height
            new_width = int(new_height * aspect_ratio)
        
        img = img.resize((new_width, new_height), Image.LANCZOS)
        
        return ImageTk.PhotoImage(img)
        
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None