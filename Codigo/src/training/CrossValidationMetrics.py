import os
import json
import math
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from .Runner import Runner

class CrossValidationMetrics:
    def __init__(self, plant_name: str, metrics: list):
        self.metrics = metrics

        self.fold_train_losses = []
        self.fold_validation_losses = []
        self.fold_test_losses = []
        
        self.fold_train_metrics = {name: [] for name in metrics}
        self.fold_validation_metrics = {name: [] for name in metrics}
        self.fold_test_metrics = {name: [] for name in metrics}
        
        self.plant_name = plant_name
        self.__check_dir_structure()

    def __plot_kfold_results(self, fold_results, title, path=None):
        plt.figure(figsize=(10, 6))
        
        for fold_idx, result in enumerate(fold_results):
            plt.plot(result, label=f'Fold {fold_idx+1}')
        
        mean_result = np.mean(fold_results, axis=0)
        plt.plot(mean_result, 'k--', linewidth=2, label='Média')
        
        plt.title(title)
        plt.xlabel('Epochs')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if path is not None:
            plt.savefig(path)
            plt.close()
        else:
            plt.show()
    
    def __plot_metrics_grid(self, metrics_dict, title, save_path=None):
        n_metrics = len(metrics_dict)
        cols = 2
        rows = math.ceil(n_metrics / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        axes = axes.flatten() if n_metrics > 1 else [axes]
        
        for idx, (metric_name, folds_data) in enumerate(metrics_dict.items()):
            ax = axes[idx]

            for fold_idx, curve in enumerate(folds_data):
                ax.plot(curve, label=f'Fold {fold_idx+1}', alpha=0.7)

            mean_curve = np.mean(folds_data, axis=0)
            ax.plot(mean_curve, 'k--', linewidth=2, label='Média')
            ax.set_title(metric_name.capitalize())
            ax.set_xlabel('Epochs')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        
        for j in range(idx+1, len(axes)):
            axes[j].axis('off')
        
        fig.suptitle(title, fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        if save_path is not None:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()

    def __check_dir_structure(self):
        if not os.path.exists(f'models/{self.plant_name}'):
            os.makedirs(f'models/{self.plant_name}')
            
        if not os.path.exists(f'img/{self.plant_name}'):
            os.makedirs(f'img/{self.plant_name}')

    def save_model(self, runner: Runner, test_loader: DataLoader, classes: list[str], fold_idx: int):
        torch.save(runner.model.state_dict(), f'models/{self.plant_name}/fold_{fold_idx + 1}.pt')
        
        classes_path = f'models/{self.plant_name}/classes.json'
        if not os.path.exists(classes_path):
            with open(classes_path, 'w') as f:
                json.dump(classes, f)
        
        test_loss, test_metrics = runner.test(test_loader)
        
        self.fold_train_losses.append(runner.train_loss)
        self.fold_validation_losses.append(runner.validation_loss)
        self.fold_test_losses.append(test_loss)
        
        for name in self.metrics:
            self.fold_train_metrics[name].append(runner.train_metrics_history[name])
            self.fold_validation_metrics[name].append(runner.validation_metrics_history[name])
            self.fold_test_metrics[name].append(test_metrics[name])
            
        runner.plot_loss(f'img/{self.plant_name}/fold_{fold_idx + 1}_loss.png')
        runner.plot_metrics(f'img/{self.plant_name}/fold_{fold_idx + 1}_metrics.png')
        
    def evaluate(self):
        # Keep existing plots
        self.__plot_kfold_results(self.fold_train_losses, f'{self.plant_name} - Train Loss', f'img/{self.plant_name}/kfold_train_loss.png')
        self.__plot_kfold_results(self.fold_validation_losses, f'{self.plant_name} - Validation Loss', f'img/{self.plant_name}/kfold_validation_loss.png')
        
        self.__plot_metrics_grid(
            self.fold_train_metrics,
            f'{self.plant_name} - Training Metrics',
            f'img/{self.plant_name}/kfold_training_metrics.png'
        )
        
        self.__plot_metrics_grid(
            self.fold_validation_metrics,
            f'{self.plant_name} - Validation Metrics',
            f'img/{self.plant_name}/kfold_validation_metrics.png'
        )
        
        # Prepare output text
        output_text = []
        output_text.append('\nFinal results K-fold cross-validation train:')
        output_text.append(f"{'='*50}")
        
        test_loss = np.mean([loss[-1] for loss in self.fold_validation_losses])
        test_loss_std = np.std([loss[-1] for loss in self.fold_validation_losses])
        output_text.append(f'Validation Loss: {test_loss:.4f} ± {test_loss_std:.4f}')
        
        for name in self.metrics:
            metric = np.mean([metrics[-1] for metrics in self.fold_validation_metrics[name]])
            metric_std = np.std([metrics[-1] for metrics in self.fold_validation_metrics[name]])
            output_text.append(f'Validation {name.capitalize()}: {metric:.4f} ± {metric_std:.4f}')
        
        output_text.append(f'\nFinal results K-fold cross-validation tests:')
        output_text.append(f"{'='*50}")
        
        test_loss = np.mean(self.fold_test_losses)
        test_loss_std = np.std(self.fold_test_losses)
        output_text.append(f'Test Loss: {test_loss:.4f} ± {test_loss_std:.4f}')
        
        for name in self.metrics:
            metric = np.mean(self.fold_test_metrics[name])
            metric_std = np.std(self.fold_test_metrics[name])
            output_text.append(f'Test {name.capitalize()}: {metric:.4f} ± {metric_std:.4f}')
        
        # Save to file
        results_path = f'img/{self.plant_name}/kfold_results.txt'
        with open(results_path, 'w') as f:
            f.write('\n'.join(output_text))
        
        # Also print to console
        print('\n'.join(output_text))
            
    
        