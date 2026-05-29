import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import CNN
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PrivacyMetrics:
    """Calculate privacy metrics: UE, RT, UL"""
    
    def __init__(self):
        self.metrics = {}
    
    def accuracy(self, model, data_loader):
        """Calculate accuracy"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        return correct / total
    
    def get_predictions(self, model, data_loader):
        """Get model predictions"""
        model.eval()
        predictions = []
        
        with torch.no_grad():
            for data, _ in data_loader:
                data = data.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                predictions.extend(pred.cpu().numpy())
        
        return np.array(predictions)
    
    def unlearning_effectiveness(self, model_before, model_after, forget_loader, test_loader):
        """
        UE (Unlearning Effectiveness):
        Measures how well forgotten samples are misclassified post-unlearning
        Higher UE = more effective unlearning
        """
        acc_before = self.accuracy(model_before, forget_loader)
        acc_after = self.accuracy(model_after, forget_loader)
        
        # UE = how much accuracy dropped on forgotten data
        ue = acc_before - acc_after
        
        return {
            'accuracy_before': acc_before,
            'accuracy_after': acc_after,
            'UE': ue
        }
    
    def retain_test(self, model_before, model_after, retain_loader):
        """
        RT (Retain Test):
        Measures how well the model still performs on retained data
        Higher RT = better retention of knowledge on kept data
        """
        acc_before = self.accuracy(model_before, retain_loader)
        acc_after = self.accuracy(model_after, retain_loader)
        
        # RT = accuracy on retained data post-unlearning
        # Should be high to show we didn't forget important data
        rt = acc_after
        retention_loss = max(0, acc_before - acc_after)
        
        return {
            'accuracy_before': acc_before,
            'accuracy_after': acc_after,
            'RT': rt,
            'retention_loss': retention_loss
        }
    
    def unlearn_metric(self, model_before, model_after, forget_loader, retain_loader):
        """
        UL (Unlearn metric):
        Composite metric combining unlearning effectiveness and retention
        UL = (UE) / (1 + retention_loss) - balances unlearning vs retention
        """
        ue_result = self.unlearning_effectiveness(model_before, model_after, forget_loader, None)
        rt_result = self.retain_test(model_before, model_after, retain_loader)
        
        ue = ue_result['UE']
        retention_loss = rt_result['retention_loss']
        
        # UL combines both metrics - higher is better
        # Avoid division by zero
        ul = ue / (1 + retention_loss + 1e-6)
        
        return {
            'UE': ue,
            'RT': rt_result['RT'],
            'UL': ul,
            'forget_acc_before': ue_result['accuracy_before'],
            'forget_acc_after': ue_result['accuracy_after'],
            'retain_acc_before': rt_result['accuracy_before'],
            'retain_acc_after': rt_result['accuracy_after'],
            'retention_loss': retention_loss
        }


def evaluate_privacy_metrics():
    """Evaluate privacy metrics for unlearning"""
    
    print("="*70)
    print("Privacy Metrics Evaluation")
    print("="*70)
    
    # Load datasets
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Create forget and retain sets
    forget_indices = [i for i, (_, label) in enumerate(train_dataset) if label == 0][:1000]
    retain_indices = [i for i in range(len(train_dataset)) if i not in forget_indices]
    
    forget_dataset = Subset(train_dataset, forget_indices)
    retain_dataset = Subset(train_dataset, retain_indices)
    
    forget_loader = DataLoader(forget_dataset, batch_size=1000)
    retain_loader = DataLoader(retain_dataset, batch_size=1000)
    test_loader = DataLoader(test_dataset, batch_size=1000)
    
    # Load models
    print("\nLoading models...")
    model_before = CNN().to(device)
    model_before.load_state_dict(torch.load("sisa_aggregated_model.pth", map_location=device))
    
    # For comparison, we'll use the unlearned model if available
    try:
        model_after = CNN().to(device)
        model_after.load_state_dict(torch.load("unlearned_model.pth", map_location=device))
    except:
        print("  unlearned_model.pth not found, using a new model as baseline")
        model_after = CNN().to(device)
    
    # Calculate metrics
    metrics = PrivacyMetrics()
    
    print("\nCalculating privacy metrics...")
    results = metrics.unlearn_metric(model_before, model_after, forget_loader, retain_loader)
    
    print("\n" + "="*70)
    print("Privacy Metrics Results")
    print("="*70)
    print(f"\nUnlearning Effectiveness (UE): {results['UE']:.4f}")
    print(f"  - Forget accuracy before: {results['forget_acc_before']:.4f}")
    print(f"  - Forget accuracy after:  {results['forget_acc_after']:.4f}")
    
    print(f"\nRetain Test (RT): {results['RT']:.4f}")
    print(f"  - Retain accuracy before: {results['retain_acc_before']:.4f}")
    print(f"  - Retain accuracy after:  {results['retain_acc_after']:.4f}")
    print(f"  - Retention loss: {results['retention_loss']:.4f}")
    
    print(f"\nUnlearn Metric (UL): {results['UL']:.4f}")
    print("  (Composite metric: UE / (1 + retention_loss))")
    
    # Save results
    import json
    with open('privacy_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nMetrics saved to privacy_metrics.json")
    
    return results


if __name__ == "__main__":
    results = evaluate_privacy_metrics()
