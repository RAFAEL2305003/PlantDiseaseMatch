import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Dict, Any
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset, Subset

from .PlantDiseaseDataset import PlantDiseaseDataset

class KFoldPlantDisease:
    def __init__(
        self,
        plant: str,
        root_dir: str = None,
        download: bool = False,
        transform: Optional[callable] = None,
        n_folds: int = 5,
        normalization: bool = False,
        augmentation: bool = False,
        augmentation_params: Optional[Dict[str, Any]] = None,
        seed: int = 42
    ) -> None:
        self.plant = plant
        self.root_dir = root_dir
        self.transform = transform
        self.n_folds = n_folds
        self.normalization = normalization
        self.augmentation = augmentation
        self.augmentation_params = augmentation_params
        self.seed = seed
        
        if root_dir is None:
            self.full_dataset = PlantDiseaseDataset(
                plant=plant,
                transform=transform,
                normalization=normalization,
                download=download,
                augmentation=augmentation,
                augmentation_params=augmentation_params
            )
        else:
            self.full_dataset = PlantDiseaseDataset(
                plant=plant,
                root_dir=root_dir,
                transform=transform,
                normalization=normalization,
                download=download,
                augmentation=augmentation,
                augmentation_params=augmentation_params
            )
        
        self.fold_indices = self._prepare_kfold_splits()
        
    def _prepare_kfold_splits(self) -> list[Tuple[list[int], list[int]]]:
        all_labels = [label for _, label in self.full_dataset.get_files()]
        all_indices = range(len(self.full_dataset))
        
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        fold_indices = list(skf.split(all_indices, all_labels))
        
        return fold_indices
    
    def get_fold(self, fold_idx: int, val_size: float = 0.1) -> Tuple[Dataset, Dataset, Dataset]:
        if fold_idx < 0 or fold_idx >= self.n_folds:
            raise ValueError(f"fold_idx deve estar entre 0 e {self.n_folds-1}")
        
        train_indices, test_indices = self.fold_indices[fold_idx]
        
        all_labels = [label for _, label in self.full_dataset.get_files()]
        train_labels = [all_labels[i] for i in train_indices]
        
        split = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=self.seed)
        
        train_ids, val_ids = next(split.split(train_indices, train_labels))
        
        final_train_indices = [train_indices[i] for i in train_ids]
        val_indices = [train_indices[i] for i in val_ids]
        
        train_dataset = Subset(self.full_dataset, final_train_indices)
        val_dataset = Subset(self.full_dataset, val_indices)
        test_dataset = Subset(self.full_dataset, test_indices)
        
        return train_dataset, val_dataset, test_dataset
    
    def get_all_folds(self, val_size: float = 0.1) -> list[Tuple[Dataset, Dataset, Dataset]]:
        folds = []
        for fold_idx in range(self.n_folds):
            folds.append(self.get_fold(fold_idx, val_size=val_size))
        return folds
    
    def get_classes(self) -> list[str]:
        return self.full_dataset.classes
    
    def num_classes(self) -> int:
        return len(self.full_dataset.classes)
    
    def plot_cv_indices(self, lw: int = 10, cmap_cv=plt.cm.RdYlBu, cmap_data=plt.cm.Set1, xlim: tuple[int, int] | None = None):
        fig, ax = plt.subplots(figsize=(12, 6))

        n_samples = len(self.full_dataset)
        X = np.arange(n_samples)
        all_labels = [label for _, label in self.full_dataset.get_files()]
        y = np.array(all_labels)

        cv = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.seed
        )

        for ii, (tr, tt) in enumerate(cv.split(X, y)):
            indices = np.full(n_samples, np.nan)
            indices[tt] = 1
            indices[tr] = 0

            ax.scatter(
                X,
                np.full(n_samples, ii + 0.5),
                c=indices,
                marker="_",
                lw=lw,
                cmap=cmap_cv,
                vmin=-0.2,
                vmax=1.2,
            )

        ax.scatter(
            X,
            np.full(n_samples, ii + 1.5),
            c=y,
            marker="_",
            lw=lw,
            cmap=cmap_data
        )

        group = np.zeros(n_samples)
        ax.scatter(
            X,
            np.full(n_samples, ii + 2.5),
            c=group,
            marker="_",
            lw=lw,
            cmap=cmap_data
        )

        yticklabels = list(range(self.n_folds)) + ["class", "group"]
        ax.set(
            yticks=np.arange(self.n_folds + 2) + 0.5,
            yticklabels=yticklabels,
            xlabel="Sample index",
            ylabel="CV iteration",
            ylim=[self.n_folds + 2.2, -0.2],
        )
        
        if xlim:
            ax.set_xlim(xlim)
        else:
            ax.set_xlim(0, n_samples)

        ax.set_title(type(cv).__name__, fontsize=15)

        save_dir = os.path.join("img", self.plant)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, "cv_indices.png")
        fig.savefig(file_path)
        plt.close(fig)

        return ax