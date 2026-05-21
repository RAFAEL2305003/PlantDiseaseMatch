import torch

from torch import nn, optim
from torchvision import transforms
from torchmetrics import Accuracy, F1Score, Recall, Precision
from src.training import KFoldPlantDisease, PlantDiseaseModel, Runner, CrossValidationMetrics
from torch.utils.data import DataLoader, Dataset
from src.server.config import Config

import torch.multiprocessing as mp
from torch.utils.data import DataLoader

def optimized_dataloader(
    dataset: Dataset, 
    batch_size: int, 
    shuffle: bool = False,
    prefetch_factor: int = 4,
    persistent_workers: bool = True,
) -> DataLoader:

    num_workers = min(mp.cpu_count(), 8)
        
    return DataLoader(
        dataset,
        shuffle = shuffle,
        batch_size = batch_size,
        num_workers = num_workers,
        prefetch_factor = prefetch_factor if num_workers > 0 else None,
        persistent_workers = persistent_workers if num_workers > 0 else False,
    )

if __name__ == '__main__':
    plant_name = 'Coffee'
    n_folds = 5
    batch_size = 64
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    transformation = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(Config.IMAGE_SIZE)
    ])

    kfold_manager = KFoldPlantDisease(
        plant=plant_name,
        transform=transformation,
        n_folds=n_folds,
        augmentation=True, 
        augmentation_params = {
            'rotation_range': 20,
            'width_shift_range': 0.15,
            'height_shift_range': 0.15,
            'zoom_range': 0.2,
            'horizontal_flip': True,
            'vertical_flip': False
        }
    )

    metric_analyzer = CrossValidationMetrics(
        metrics=['accuracy', 'f1', 'recall', 'precision'],
        plant_name=plant_name
    )
    
    number_classes = kfold_manager.num_classes()
    print(f'Planta: {plant_name}, Número de classes: {number_classes}')
    print(f'Classes: {kfold_manager.get_classes()}')
    
    for fold_idx in range(n_folds):
        print(f"\n{'='*40}")
        print(f'Treinando fold {fold_idx + 1}/{n_folds}')
        print(f"{'='*40}")
        
        train_dataset, validation_dataset, test_dataset = kfold_manager.get_fold(fold_idx)
        print(f"Total de imagens: {len(train_dataset) + len(validation_dataset) + len(test_dataset)}")
        
        train_loader = optimized_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
        validation_loader = optimized_dataloader(validation_dataset, batch_size=batch_size)
        test_loader = optimized_dataloader(test_dataset, batch_size=batch_size)
        
        model = PlantDiseaseModel(train_dataset[0][0].shape, number_classes)
        
        runner = Runner(
            model = model,
            criterion = nn.CrossEntropyLoss(),
            optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5),
            device = device,
            metrics = {
                'accuracy': Accuracy(task='multiclass', num_classes=number_classes, average='macro'),
                'f1': F1Score(task='multiclass', num_classes=number_classes, average='macro'),
                'recall': Recall(task='multiclass', num_classes=number_classes, average='macro'),
                'precision': Precision(task='multiclass', num_classes=number_classes, average='macro')
            }
        )
        
        runner.run(train_loader, validation_loader, epochs=200)
        metric_analyzer.save_model(runner, test_loader, kfold_manager.get_classes(), fold_idx)
    
    metric_analyzer.evaluate()
    kfold_manager.plot_cv_indices()
    
    