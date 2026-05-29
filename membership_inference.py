import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import CNN
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MembershipInferenceAttack:
    """Membership Inference Attack (MIA) evaluation"""
    
    def __init__(self):
        self.member_scores = None
        self.non_member_scores = None
    
    def compute_confidence(self, model, data_loader):
        """Compute confidence scores (max softmax probability)"""
        model.eval()
        confidences = []
        
        with torch.no_grad():
            for data, _ in data_loader:
                data = data.to(device)
                output = model(data)
                probs = torch.softmax(output, dim=1)
                max_probs = probs.max(dim=1)[0]
                confidences.extend(max_probs.cpu().numpy())
        
        return np.array(confidences)
    
    def compute_loss(self, model, data_loader):
        """Compute cross-entropy loss for each sample"""
        model.eval()
        criterion = nn.CrossEntropyLoss(reduction='none')
        losses = []
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                batch_losses = criterion(output, target)
                losses.extend(batch_losses.cpu().numpy())
        
        return np.array(losses)
    
    def attack_confidence(self, model, member_loader, non_member_loader):
        """MIA using confidence scores"""
        print("\nMembership Inference Attack - Confidence Based")
        
        self.member_scores = self.compute_confidence(model, member_loader)
        self.non_member_scores = self.compute_confidence(model, non_member_loader)
        
        # Labels: 1 = member, 0 = non-member
        y_true = np.concatenate([np.ones_like(self.member_scores), 
                                 np.zeros_like(self.non_member_scores)])
        y_scores = np.concatenate([self.member_scores, self.non_member_scores])
        
        auc_score = roc_auc_score(y_true, y_scores)
        
        print(f"  Member avg confidence: {self.member_scores.mean():.4f}")
        print(f"  Non-member avg confidence: {self.non_member_scores.mean():.4f}")
        print(f"  AUC Score: {auc_score:.4f}")
        
        return auc_score
    
    def attack_loss(self, model, member_loader, non_member_loader):
        """MIA using loss-based approach"""
        print("\nMembership Inference Attack - Loss Based")
        
        member_losses = self.compute_loss(model, member_loader)
        non_member_losses = self.compute_loss(model, non_member_loader)
        
        # Labels: 1 = member, 0 = non-member
        # Members should have lower loss if overfitting occurred
        y_true = np.concatenate([np.ones_like(member_losses), 
                                 np.zeros_like(non_member_losses)])
        y_scores = np.concatenate([1 - member_losses / (member_losses.max() + 1e-6),
                                   1 - non_member_losses / (non_member_losses.max() + 1e-6)])
        
        auc_score = roc_auc_score(y_true, y_scores)
        
        print(f"  Member avg loss: {member_losses.mean():.4f}")
        print(f"  Non-member avg loss: {non_member_losses.mean():.4f}")
        print(f"  AUC Score: {auc_score:.4f}")
        
        return auc_score
    
    def compute_privacy_leakage(self, model_before, model_after, 
                               member_loader, non_member_loader):
        """Compute privacy leakage due to unlearning"""
        print("\nPrivacy Leakage Analysis")
        
        # MIA on original model
        auc_before = self.attack_confidence(model_before, member_loader, non_member_loader)
        
        # MIA on unlearned model
        auc_after = self.attack_confidence(model_after, member_loader, non_member_loader)
        
        # Privacy improvement: higher difference means better unlearning
        privacy_improvement = auc_before - auc_after
        
        print(f"\n  AUC before unlearning: {auc_before:.4f}")
        print(f"  AUC after unlearning: {auc_after:.4f}")
        print(f"  Privacy improvement: {privacy_improvement:.4f}")
        
        return {
            'auc_before': auc_before,
            'auc_after': auc_after,
            'privacy_improvement': privacy_improvement
        }


def evaluate_mia():
    """Evaluate membership inference attacks"""
    
    print("="*70)
    print("Membership Inference Attack Evaluation")
    print("="*70)
    
    # Load datasets
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Create member and non-member sets
    # Members: samples from training set
    # Non-members: samples from test set
    member_indices = np.random.choice(len(train_dataset), size=5000, replace=False)
    non_member_indices = np.random.choice(len(test_dataset), size=5000, replace=False)
    
    member_dataset = Subset(train_dataset, member_indices)
    non_member_dataset = Subset(test_dataset, non_member_indices)
    
    member_loader = DataLoader(member_dataset, batch_size=1000)
    non_member_loader = DataLoader(non_member_dataset, batch_size=1000)
    
    # Load models
    print("\nLoading models for MIA...")
    model_before = CNN().to(device)
    model_before.load_state_dict(torch.load("sisa_aggregated_model.pth", map_location=device))
    
    try:
        model_after = CNN().to(device)
        model_after.load_state_dict(torch.load("unlearned_model.pth", map_location=device))
    except:
        print("  unlearned_model.pth not found, using a new model")
        model_after = CNN().to(device)
    
    # Run MIA
    mia = MembershipInferenceAttack()
    
    print("\n" + "-"*70)
    print("MIA on Original Model (Before Unlearning)")
    print("-"*70)
    auc_before = mia.attack_confidence(model_before, member_loader, non_member_loader)
    
    print("\n" + "-"*70)
    print("MIA on Model After Unlearning")
    print("-"*70)
    auc_after = mia.attack_confidence(model_after, member_loader, non_member_loader)
    
    print("\n" + "-"*70)
    print("Loss-Based MIA")
    print("-"*70)
    auc_loss = mia.attack_loss(model_after, member_loader, non_member_loader)
    
    # Summary
    print("\n" + "="*70)
    print("MIA Summary")
    print("="*70)
    print(f"Confidence-based MIA AUC (before): {auc_before:.4f}")
    print(f"Confidence-based MIA AUC (after):  {auc_after:.4f}")
    print(f"Loss-based MIA AUC:                {auc_loss:.4f}")
    print(f"\nPrivacy improvement: {auc_before - auc_after:.4f}")
    print("  (Higher improvement = better privacy after unlearning)")
    
    # Save results
    import json
    results = {
        'confidence_auc_before': float(auc_before),
        'confidence_auc_after': float(auc_after),
        'loss_auc': float(auc_loss),
        'privacy_improvement': float(auc_before - auc_after)
    }
    
    with open('mia_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nMIA results saved to mia_results.json")
    
    return results


if __name__ == "__main__":
    results = evaluate_mia()
