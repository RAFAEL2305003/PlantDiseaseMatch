import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os

from api_client import PlantDiseaseApiClient
from image_utils import get_image_preview

class ImagePreviewCard:
    def __init__(self, parent, image_path):
        self.frame = ttk.LabelFrame(parent, padding="5")
        self.frame.pack(side=tk.LEFT, padx=5, pady=5)
        
        self.image_path = image_path
        
        preview_img = get_image_preview(image_path, 100, 100)
        if preview_img:
            img_label = ttk.Label(self.frame, image=preview_img)
            img_label.image = preview_img
            img_label.pack()
        
        filename = os.path.basename(image_path)
        name_label = ttk.Label(self.frame, text=filename, wraplength=100, font=('TkDefaultFont', 8))
        name_label.pack(pady=(5, 0))
        
        remove_btn = ttk.Button(self.frame, text="Remove", command=self.remove_image, width=8)
        remove_btn.pack(pady=(5, 0))
    
    def remove_image(self):
        if hasattr(self.frame.master.master, 'remove_image'):
            self.frame.master.master.remove_image(self.image_path)

class ResultCard:
    def __init__(self, parent, result_data, image_path=None):
        self.frame = ttk.LabelFrame(parent, padding="10")
        self.frame.pack(fill=tk.X, padx=5, pady=5)
        
        main_container = ttk.Frame(self.frame)
        main_container.pack(fill=tk.BOTH, expand=True)
        
        image_frame = ttk.Frame(main_container)
        image_frame.pack(side=tk.LEFT, padx=(0, 15))
        
        info_frame = ttk.Frame(main_container)
        info_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        if image_path and os.path.exists(image_path):
            preview_img = get_image_preview(image_path, 120, 120)
            if preview_img:
                img_label = ttk.Label(image_frame, image=preview_img)
                img_label.image = preview_img
                img_label.pack()
        
        filename = result_data.get('filename', 'Unknown')
        filename_label = ttk.Label(info_frame, text=f"File: {filename}", font=('TkDefaultFont', 9, 'bold'))
        filename_label.pack(anchor=tk.W)
        
        if result_data.get('status') == 'error' or 'error' in result_data:
            error_text = result_data.get('error', 'Unknown error')
            error_label = ttk.Label(info_frame, text=f"Error: {error_text}", foreground='red')
            error_label.pack(anchor=tk.W, pady=(5, 0))
        else:
            disease = result_data.get('disease', 'Unknown')
            confidence = result_data.get('confidence', 0)
            
            disease_label = ttk.Label(info_frame, text=f"Disease: {disease}", font=('TkDefaultFont', 10, 'bold'))
            disease_label.pack(anchor=tk.W, pady=(5, 0))

            confidence_color = self.get_confidence_color(confidence)
            confidence_label = ttk.Label(info_frame, text=f"Confidence: {confidence}%", foreground=confidence_color)
            confidence_label.pack(anchor=tk.W, pady=(2, 0))

            progress_frame = ttk.Frame(info_frame)
            progress_frame.pack(fill=tk.X, pady=(5, 0))
            
            progress_bar = ttk.Progressbar(progress_frame, length=200, mode='determinate')
            progress_bar.pack(anchor=tk.W)
            progress_bar['value'] = confidence
    
    def get_confidence_color(self, confidence):
        if confidence >= 80:
            return 'green'
        elif confidence >= 60:
            return 'orange'
        else:
            return 'red'

class PlantDiseaseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Plant Disease Identification")
        self.root.geometry("1200x900")
        self.root.resizable(True, True)
        
        self.api_client = PlantDiseaseApiClient()
        
        self.selected_image_paths = []
        self.contribute_image_path = None
        
        self.create_ui()
    
    def create_ui(self):
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        predict_tab = ttk.Frame(notebook)
        contribute_tab = ttk.Frame(notebook)
        
        notebook.add(predict_tab, text="Diagnose Disease")
        notebook.add(contribute_tab, text="Contribute Image")
        
        self.setup_predict_tab(predict_tab)
        self.setup_contribute_tab(contribute_tab)
    
    def setup_predict_tab(self, parent):
        controls_frame = ttk.Frame(parent, padding="10")
        controls_frame.pack(fill=tk.X)
        
        ttk.Label(controls_frame, text="Select Plant Type:").pack(side=tk.LEFT, padx=(0, 10))
        
        self.plant_var = tk.StringVar()
        plant_dropdown = ttk.Combobox(controls_frame, textvariable=self.plant_var, state="readonly", width=15)
        plant_dropdown['values'] = self.api_client.supported_plants
        if self.api_client.supported_plants:
            plant_dropdown.current(0)
        plant_dropdown.pack(side=tk.LEFT, padx=(0, 20))
        
        select_btn = ttk.Button(controls_frame, text="Select Images", command=self.select_images)
        select_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        clear_btn = ttk.Button(controls_frame, text="Clear Selection", command=self.clear_selection)
        clear_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        predict_btn = ttk.Button(controls_frame, text="Diagnose Diseases", command=self.predict_diseases)
        predict_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.status_label = ttk.Label(controls_frame, text="No images selected")
        self.status_label.pack(side=tk.RIGHT)
        
        # Frame para preview das imagens selecionadas
        preview_section = ttk.LabelFrame(parent, text="Selected Images", padding="10")
        preview_section.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        # Canvas com scroll para os previews
        preview_canvas = tk.Canvas(preview_section, height=130)
        preview_scrollbar = ttk.Scrollbar(preview_section, orient="horizontal", command=preview_canvas.xview)
        self.preview_frame = ttk.Frame(preview_canvas)
        
        self.preview_frame.bind(
            "<Configure>",
            lambda e: preview_canvas.configure(scrollregion=preview_canvas.bbox("all"))
        )
        
        preview_canvas.create_window((0, 0), window=self.preview_frame, anchor="nw")
        preview_canvas.configure(xscrollcommand=preview_scrollbar.set)
        
        preview_canvas.pack(side="top", fill="x", expand=False)
        preview_scrollbar.pack(side="bottom", fill="x")
        
        results_frame = ttk.LabelFrame(parent, text="Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        canvas = tk.Canvas(results_frame)
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind("<MouseWheel>", _on_mousewheel)
    
    def setup_contribute_tab(self, parent):
        form_frame = ttk.Frame(parent, padding="10")
        form_frame.pack(fill=tk.X)
        
        image_frame = ttk.LabelFrame(parent, text="Image Preview", padding="10")
        image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        ttk.Label(form_frame, text="Plant Type:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        
        self.contribute_plant_var = tk.StringVar()
        contribute_plant_dropdown = ttk.Combobox(form_frame, textvariable=self.contribute_plant_var, state="readonly")
        contribute_plant_dropdown['values'] = self.api_client.supported_plants
        if self.api_client.supported_plants:
            contribute_plant_dropdown.current(0)
        contribute_plant_dropdown.grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)
        
        ttk.Label(form_frame, text="Disease Name (optional):").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        
        self.disease_var = tk.StringVar()
        disease_entry = ttk.Entry(form_frame, textvariable=self.disease_var, width=30)
        disease_entry.grid(row=1, column=1, sticky=tk.W, padx=5, pady=5)
        
        select_image_btn = ttk.Button(form_frame, text="Select Image", command=self.select_contribute_image)
        select_image_btn.grid(row=2, column=0, padx=5, pady=10)
        
        contribute_btn = ttk.Button(form_frame, text="Contribute Image", command=self.contribute_image)
        contribute_btn.grid(row=2, column=1, padx=5, pady=10)
        
        self.contribute_preview_label = ttk.Label(image_frame)
        self.contribute_preview_label.pack(fill=tk.BOTH, expand=True)
    
    def select_images(self):
        file_paths = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp"),
                ("All files", "*.*")
            ]
        )
        
        if file_paths:
            for path in file_paths:
                if path not in self.selected_image_paths:
                    self.selected_image_paths.append(path)
            
            self.update_status()
            self.update_image_previews()
    
    def remove_image(self, image_path):
        if image_path in self.selected_image_paths:
            self.selected_image_paths.remove(image_path)
            self.update_status()
            self.update_image_previews()
    
    def clear_selection(self):
        self.selected_image_paths = []
        self.update_status()
        self.update_image_previews()
        self.clear_results()
    
    def update_status(self):
        count = len(self.selected_image_paths)
        if count == 0:
            self.status_label.config(text="No images selected")
        elif count == 1:
            self.status_label.config(text="1 image selected")
        else:
            self.status_label.config(text=f"{count} images selected")
    
    def update_image_previews(self):
        for widget in self.preview_frame.winfo_children():
            widget.destroy()
        
        for image_path in self.selected_image_paths:
            ImagePreviewCard(self.preview_frame, image_path)
        
        if not self.selected_image_paths:
            no_images_label = ttk.Label(self.preview_frame, text="No images selected. Click 'Select Images' to add images.", 
                                      foreground='gray', font=('TkDefaultFont', 10, 'italic'))
            no_images_label.pack(pady=20)
    
    def clear_results(self):
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
    
    def select_contribute_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image to contribute",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.contribute_image_path = file_path
            self.update_contribute_preview()
    
    def update_contribute_preview(self):
        if hasattr(self, 'contribute_image_path') and self.contribute_image_path:
            preview_img = get_image_preview(self.contribute_image_path)
            if preview_img:
                self.contribute_preview_label.config(image=preview_img)
                self.contribute_preview_label.image = preview_img
            else:
                self.contribute_preview_label.config(image='')
                self.contribute_preview_label.image = None
    
    def predict_diseases(self):
        if not self.selected_image_paths:
            messagebox.showwarning("No Images Selected", "Please select at least one image.")
            return
        
        plant_type = self.plant_var.get()
        if not plant_type:
            messagebox.showwarning("Plant Type Required", "Please select a plant type.")
            return
        
        self.clear_results()
        
        processing_label = ttk.Label(self.scrollable_frame, text="Processing images, please wait...", font=('TkDefaultFont', 12))
        processing_label.pack(pady=20)
        
        self.root.config(cursor="wait")
        self.root.update()
        
        if len(self.selected_image_paths) == 1:
            result = self.api_client.predict_disease(plant_type, self.selected_image_paths[0])
            if 'error' in result:
                results_data = [{"filename": os.path.basename(self.selected_image_paths[0]), "error": result['error'], "status": "error"}]
            else:
                results_data = [{"filename": os.path.basename(self.selected_image_paths[0]), **result, "status": "success"}]
        else:
            response = self.api_client.predict_multiple_diseases(plant_type, self.selected_image_paths)
            if 'error' in response:
                messagebox.showerror("Error", f"Failed to process images: {response['error']}")
                self.root.config(cursor="")
                return
            results_data = response.get('results', [])
        
        processing_label.destroy()
        
        if results_data:
            total = len(results_data)
            successful = len([r for r in results_data if r.get('status') != 'error'])
            failed = total - successful
            
            summary_frame = ttk.Frame(self.scrollable_frame)
            summary_frame.pack(fill=tk.X, pady=(0, 15))
            
            ttk.Label(summary_frame, text=f"Summary: {successful} successful, {failed} failed out of {total} images", font=('TkDefaultFont', 10, 'bold')).pack()
            
            for result in results_data:
                image_path = None
                filename = result.get('filename', '')
                for path in self.selected_image_paths:
                    if os.path.basename(path) == filename:
                        image_path = path
                        break
                
                ResultCard(self.scrollable_frame, result, image_path)
        else:
            ttk.Label(self.scrollable_frame, text="No results to display").pack(pady=20)
        
        self.root.config(cursor="")
    
    def contribute_image(self):
        if not hasattr(self, 'contribute_image_path') or not self.contribute_image_path:
            messagebox.showwarning("No Image Selected", "Please select an image to contribute.")
            return
        
        plant_type = self.contribute_plant_var.get()
        if not plant_type:
            messagebox.showwarning("Plant Type Required", "Please select a plant type.")
            return
        
        disease = self.disease_var.get() if self.disease_var.get() else None
        
        self.root.config(cursor="wait")
        self.root.update()
        
        result = self.api_client.contribute_image(plant_type, self.contribute_image_path, disease)
        
        self.root.config(cursor="")
        
        if 'error' in result:
            messagebox.showerror("Error", f"Failed to contribute image: {result['error']}")
        else:
            messagebox.showinfo("Success", "Your image has been contributed successfully! Thank you for helping improve the system.")

if __name__ == "__main__":
    root = tk.Tk()
    app = PlantDiseaseApp(root)
    root.mainloop()