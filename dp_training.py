import torch
import torch.nn as nn
import torch.optim as optim
import math
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import CNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DifferentialPrivacyOptimizer:
    """Differential Privacy optimizer using noise addition"""
    
    def __init__(self, epsilon=1.0, delta=1e-5, L2_clip=1.0):
        self.epsilon = epsilon
        self.delta = delta
        self.L2_clip = L2_clip
        self.sigma = self._calculate_sigma()
    
    def _calculate_sigma(self):
        """Calculate noise standard deviation based on epsilon and delta"""
        return 0.5 * math.sqrt(2 * math.log(1.25 / self.delta)) / self.epsilon
    
    def clip_gradients(self, model, max_norm):
        """Clip gradients by L2 norm"""
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.data.mul_(clip_coef)
        
        return total_norm
    
    def add_noise(self, model):
        """Add Gaussian noise to gradients"""
        for p in model.parameters():
            if p.grad is not None:
                noise = torch.normal(0, self.sigma * self.L2_clip, size=p.grad.shape, device=device)
                p.grad.data.add_(noise)
    
    def step(self, optimizer, model):
        """Custom step with gradient clipping and noise"""
        self.clip_gradients(model, self.L2_clip)
        self.add_noise(model)
        optimizer.step()


class DPModel:
    """Model with Differential Privacy"""
    
    def __init__(self, epsilon=1.0, delta=1e-5, lr=0.003):
        self.model = CNN().to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()
        self.dp_optimizer = DifferentialPrivacyOptimizer(epsilon=epsilon, delta=delta, L2_clip=1.0)
    
    def train_epoch(self, train_loader):
        """Train for one epoch with DP"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            
            # Apply DP
            self.dp_optimizer.step(self.optimizer, self.model)
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def train(self, train_loader, epochs=3):
        """Train model with DP"""
        print(f"\nTraining with Differential Privacy (epsilon={self.dp_optimizer.epsilon}, delta={self.dp_optimizer.delta})")
        
        for epoch in range(epochs):
            avg_loss = self.train_epoch(train_loader)
            print(f"  Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}")
        
        return self.model
    
    def evaluate(self, test_loader):
        """Evaluate model"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = self.model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        return correct / total


def train_dp_model(epsilon_values=[2.0, 5.0, 10.0], epochs=15):
    """Train models with different epsilon values"""
    
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000)
    
    results = {}
    
    print("="*60)
    print("Training Models with Differential Privacy")
    print("="*60)
    
    for epsilon in epsilon_values:
        print(f"\n[DP] Training with epsilon={epsilon}")
        
        dp_model = DPModel(epsilon=epsilon, delta=1e-5, lr=0.003)
        dp_model.train(train_loader, epochs=epochs)
        accuracy = dp_model.evaluate(test_loader)
        
        results[epsilon] = accuracy
        print(f"  Final Accuracy: {accuracy:.4f}")
        
        # Save model
        torch.save(dp_model.model.state_dict(), f"dp_model_eps_{epsilon}.pth")
    
    print("\n" + "="*60)
    print("DP Training Summary")
    print("="*60)
    for epsilon, accuracy in results.items():
        print(f"  Epsilon={epsilon}: Accuracy={accuracy:.4f}")
    
    # Save results
    import json
    with open('dp_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("DP results saved to dp_results.json")
    return results


if __name__ == "__main__":
    results = train_dp_model(epsilon_values=[1.0, 2.0, 5.0], epochs=15)
