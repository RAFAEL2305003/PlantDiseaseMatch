import torch
import seaborn as sns
import matplotlib.pyplot as plt

from torch import nn, optim
from torchsummary import summary
from torchmetrics import MetricCollection
from typing import Tuple, Dict

class Runner:
    def __init__(
        self, 
        model: nn.Module = None, 
        criterion = None, 
        optimizer: optim.Optimizer = None, 
        metrics: dict[str, any] = {},
        device = 'cpu'
    ):
        if model is None:
            raise ValueError('Modelo não pode ser nulo')
        elif criterion is None:
            raise ValueError('Criterio não pode ser nulo')
        elif optimizer is None:
            raise ValueError('Otimizador não pode ser nulo')
        
        self.device = device
        
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.metrics = MetricCollection(metrics).to(self.device) if len(metrics) > 0 else None

    def summary(self):
        summary(self.model, (3, 400, 400))

    def run(self, train_loader, validation_loader, epochs: int = 10):
        self.train_loss = []
        self.validation_loss = []
        self.train_metrics_history = {k: [] for k in self.metrics.keys()}
        self.validation_metrics_history = {k: [] for k in self.metrics.keys()}

        for epoch in range(epochs):
            self.model.train()
            self.metrics.reset()
            epoch_train_loss = 0.0
            
            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                
                epoch_train_loss += loss.item()
                self.metrics.update(output, target)
            
            epoch_train_loss /= len(train_loader)
            self.train_loss.append(epoch_train_loss)
            
            train_results = self.metrics.compute()
            for k, v in train_results.items():
                self.train_metrics_history[k].append(v.item())
            

            self.model.eval()
            self.metrics.reset()
            epoch_validation_loss = 0.0
            with torch.inference_mode():
                for data, target in validation_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = self.model(data)
                    loss = self.criterion(output, target)
                    
                    epoch_validation_loss += loss.item()
                    self.metrics.update(output, target)
            
            epoch_validation_loss /= len(validation_loader)
            self.validation_loss.append(epoch_validation_loss)
            
            val_results = self.metrics.compute()
            for k, v in val_results.items():
                self.validation_metrics_history[k].append(v.item())
            
            print(f'Epoch {epoch+1}/{epochs} - Train Loss: {self.train_loss[-1]:.4f} - Validation Loss: {self.validation_loss[-1]:.4f}')
            
            if len(self.metrics) > 0:
                for k in self.metrics.keys():
                    print(f'{k.capitalize()}: {self.train_metrics_history[k][-1]:.4f} - {self.validation_metrics_history[k][-1]:.4f}', end=' ')
                print()
    
    def test(self, test_loader) -> Tuple[float, Dict[str, float]]:
        for metric in self.metrics.values():
            metric.reset()
        
        self.model.eval()
        test_loss = 0.0
        with torch.inference_mode():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                test_loss += loss.item()

                for metric in self.metrics.values():
                    metric.update(output, target)

        test_loss /= len(test_loader)
        print(f'Test Loss: {test_loss:.4f}')
        
        for k, metric in self.metrics.items():
            print(f'{k.capitalize()}: {metric.compute().item():.4f}', end=' ')
        print()
        
        return test_loss, {k: metric.compute().item() for k, metric in self.metrics.items()}
    
    def plot_loss(self, path: str = None):
        plt.figure(figsize=(12, 6))
        sns.set_style('white')
        sns.lineplot(data=self.train_loss, label='Train Loss', marker='o')
        sns.lineplot(data=self.validation_loss, label='Validation Loss', marker='o')
        plt.title('Loss')
        
        if path is not None:
            plt.savefig(path)
        
    def plot_metrics(self, path: str = None):
        grid_size = int(len(self.metrics) ** 0.5)
        _, axes = plt.subplots(grid_size, grid_size, figsize=(18, 12))
        axes = axes.flatten()
        
        epochs_range = range(1, len(self.train_metrics_history['accuracy']) + 1)

        idx = 0
        for key, _ in self.metrics.items():    
            sns.lineplot(x=epochs_range, y=self.train_metrics_history[key], marker='o', label=f'Train {key.capitalize()}', ax=axes[idx])
            sns.lineplot(x=epochs_range, y=self.validation_metrics_history[key], marker='x', label=f'Test {key.capitalize()}', ax=axes[idx])
            
            axes[idx].set_title(f'{key.capitalize()}')
            axes[idx].set_xlabel('Epochs')
            axes[idx].set_ylabel('Score')
            
            idx += 1
        
        if path is not None:
            plt.savefig(path)
