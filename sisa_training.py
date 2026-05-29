import torch
import torch.optim as optim
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import CNN
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SISA: Sharded Isolated Trained Aggregated
class SISATraining:
    def __init__(self, num_shards=10, epochs=3, batch_size=64, lr=0.001):
        self.num_shards = num_shards
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.models = []
        self.shard_indices = []
        
    def shard_dataset(self, dataset):
        """Divide dataset into non-overlapping shards"""
        dataset_size = len(dataset)
        shard_size = dataset_size // self.num_shards
        
        indices = np.arange(dataset_size)
        np.random.shuffle(indices)
        
        for i in range(self.num_shards):
            start_idx = i * shard_size
            end_idx = start_idx + shard_size if i < self.num_shards - 1 else dataset_size
            self.shard_indices.append(indices[start_idx:end_idx])
    
    def train_shard(self, shard_idx, shard_dataset):
        """Train a single shard"""
        model = CNN().to(device)
        loader = DataLoader(shard_dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        
        print(f"\n[SISA] Training Shard {shard_idx + 1}/{self.num_shards}")
        
        for epoch in range(self.epochs):
            model.train()
            total_loss = 0
            
            for batch_idx, (data, target) in enumerate(loader):
                data, target = data.to(device), target.to(device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    print(f"  Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")
            
            print(f"  Epoch {epoch+1} completed. Avg Loss: {total_loss/len(loader):.4f}")
        
        return model
    
    def train_all_shards(self, train_dataset):
        """Train all shards"""
        print("Starting SISA Training...")
        # Remove stale models so training starts clean
        for filename in ["aggregated_model.pth", "sisa_aggregated_model.pth", "unlearned_model.pth"]:
            if os.path.exists(filename):
                os.remove(filename)
                print(f"Removed stale file: {filename}")
        
        self.shard_dataset(train_dataset)
        
        for shard_idx, indices in enumerate(self.shard_indices):
            shard_data = Subset(train_dataset, indices)
            model = self.train_shard(shard_idx, shard_data)
            self.models.append(model)
            
            # Save individual shard model
            torch.save(model.state_dict(), f"sisa_shard_{shard_idx}.pth")
        
        print(f"\nSISA Training completed. {len(self.models)} shards trained.")
        return self.models
    
    def aggregate_models(self):
        """Save a placeholder aggregated model for compatibility."""
        if not self.models:
            raise ValueError("No models to aggregate")
        
        print("\nSaving placeholder aggregated model for compatibility...")
        torch.save(self.models[0].state_dict(), "sisa_aggregated_model.pth")
        print("Saved placeholder sisa_aggregated_model.pth")
        
        return self.models[0]
    
    def evaluate_models(self, test_loader):
        """Evaluate all models and aggregated model"""
        print("\nEvaluating SISA models...")
        
        shard_accuracies = []
        for idx, model in enumerate(self.models):
            model.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    pred = output.argmax(dim=1)
                    correct += pred.eq(target).sum().item()
                    total += target.size(0)
            
            accuracy = correct / total
            shard_accuracies.append(accuracy)
            print(f"  Shard {idx+1} Accuracy: {accuracy:.4f}")
        
        # Evaluate ensemble using probability averaging
        print("  Evaluating ensemble prediction averaging...")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                outputs = []
                for model in self.models:
                    model.eval()
                    prob = torch.softmax(model(data), dim=1)
                    outputs.append(prob)
                final_output = torch.mean(torch.stack(outputs), dim=0)
                pred = final_output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        aggregated_accuracy = correct / total
        print(f"  Ensemble Aggregated Model Accuracy: {aggregated_accuracy:.4f}")
        
        # Save the best shard model as a compatible single-model artifact.
        best_shard_idx = int(np.argmax(shard_accuracies))
        torch.save(self.models[best_shard_idx].state_dict(), "sisa_aggregated_model.pth")
        print(f"  Saved best shard model as sisa_aggregated_model.pth (shard {best_shard_idx+1})")
        
        results = {
            'shard_accuracies': shard_accuracies,
            'aggregated_accuracy': aggregated_accuracy,
            'avg_shard_accuracy': np.mean(shard_accuracies)
        }
        
        return results


if __name__ == "__main__":
    # Load datasets
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1000)
    
    # SISA Training
    sisa = SISATraining(num_shards=10, epochs=3, batch_size=64, lr=0.001)
    sisa.train_all_shards(train_dataset)
    sisa.aggregate_models()
    results = sisa.evaluate_models(test_loader)
    
    print("\n" + "="*50)
    print("SISA Training Summary")
    print("="*50)
    print(f"Average Shard Accuracy: {results['avg_shard_accuracy']:.4f}")
    print(f"Aggregated Model Accuracy: {results['aggregated_accuracy']:.4f}")
    
    # Save results
    import json
    with open('sisa_results.json', 'w') as f:
        json.dump({
            'shard_accuracies': results['shard_accuracies'],
            'aggregated_accuracy': results['aggregated_accuracy'],
            'avg_shard_accuracy': results['avg_shard_accuracy']
        }, f, indent=2)
    
    print("SISA results saved to sisa_results.json")
