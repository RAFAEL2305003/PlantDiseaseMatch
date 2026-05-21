import cv2
import pathlib as pl
from typing import Optional, Dict, Any
from torch.utils.data import Dataset
from torchvision import transforms

ROOT_DIR: str = './data'

class PlantDiseaseDataset(Dataset):
    def __init__(
        self, 
        plant: str,
        root_dir: str = ROOT_DIR,
        transform: Optional[callable] = None,
        download: bool = False,
        normalization: bool = False,
        augmentation: bool = False,
        augmentation_params: Optional[Dict[str, Any]] = None
    ) -> None:
        super(PlantDiseaseDataset, self).__init__()
        
        self.transform = transform
        self.normalization = normalization
        self.augmentation = augmentation
        
        self.augmentation_params = {
            'rotation_range': 15,     # degrees
            'width_shift_range': 0.1, # fraction of total width
            'height_shift_range': 0.1, # fraction of total height
            'zoom_range': 0.1,        # fraction of zoom
            'horizontal_flip': True,
            'vertical_flip': False
        }
        
        if augmentation_params:
            self.augmentation_params.update(augmentation_params)
        
        self.root_dir = pl.Path(root_dir) 

        if download: self.__download()
        
        self.root_dir = self.root_dir / 'PlantDiseaseDataset'
        
        plants = [d.name for d in self.root_dir.iterdir() if d.is_dir()]
        if plant not in plants:
            raise ValueError(f'Invalid plant name. Available plants: {plants}')
            
        self.root_dir = self.root_dir / plant
        self.classes = [d.name for d in self.root_dir.iterdir() if d.is_dir()]
        self.classes_idx = {c: i for i, c in enumerate(self.classes)}
        
        self.__files = []
        
        for directory in self.root_dir.iterdir():
            if directory.is_dir():
                for file in directory.iterdir():
                    if file.is_file() and file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        self.__files.append((file, self.__get_label(file)))
            
    def __get_augmentation_transforms(self):
        aug_transforms = []
        
        if self.augmentation_params['rotation_range'] > 0:
            aug_transforms.append(transforms.RandomRotation(
                degrees=self.augmentation_params['rotation_range']
            ))
        
        if (self.augmentation_params['width_shift_range'] > 0 or 
            self.augmentation_params['height_shift_range'] > 0):
            aug_transforms.append(transforms.RandomAffine(
                degrees=0,
                translate=(
                    self.augmentation_params['width_shift_range'],
                    self.augmentation_params['height_shift_range']
                )
            ))
        
        if self.augmentation_params['zoom_range'] > 0:
            scale_range = (1-self.augmentation_params['zoom_range'], 
                           1+self.augmentation_params['zoom_range'])
            aug_transforms.append(transforms.RandomAffine(
                degrees=0,
                scale=scale_range
            ))
        
        if self.augmentation_params['horizontal_flip']:
            aug_transforms.append(transforms.RandomHorizontalFlip())
            
        if self.augmentation_params['vertical_flip']:
            aug_transforms.append(transforms.RandomVerticalFlip())
        
        return transforms.Compose(aug_transforms)        
    
    def __len__(self) -> int:
        return len(self.__files)

    def __getitem__(self, idx: int) -> tuple:
        img_path, label = self.__files[idx]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.normalization:
            img = img.astype('float32') / 255.0
        
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        
        if self.augmentation:
            aug_transform = self.__get_augmentation_transforms()
            img = aug_transform(img)
        
        return img, label

    def __get_label(self, file: pl.Path) -> int:
        return self.classes_idx[file.parent.name]

    def __download(self):
        import tarfile
        import gdown

        url = 'https://drive.google.com/file/d/1QRQqS6DXeTxg9KGQcuxsWCI-vaaeMHhp/view?usp=sharing'
        tar_filename = 'PlantDiseaseDataset.tar'
        tar_path = self.root_dir / tar_filename

        if not tar_path.exists():
            self.root_dir.mkdir(parents=True, exist_ok=True)

            print(f'Downloading dataset to {tar_path}...')
            result = gdown.download(url, str(tar_path), quiet=False, fuzzy=True)
            if result is None or not tar_path.exists():
                raise RuntimeError("Falha no download do dataset.")
            
            print(f'Unpacking the dataset to {self.root_dir}...')
            with tarfile.open(tar_path, 'r:') as tar:
                tar.extractall(path=self.root_dir)
        else:
            print(f'File already exists at {tar_path}.')
    
    def get_files(self) -> list:
        return self.__files