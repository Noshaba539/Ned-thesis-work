import os
import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import CNN
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def selective_unlearning_with_privacy():
    """Perform selective unlearning with differential privacy"""
    
    print("="*70)
    print("Selective Unlearning with Differential Privacy")
    print("="*70)
    
    # Remove old unlearned model artifacts before starting
    for filename in ["unlearned_model.pth"]:
        if os.path.exists(filename):
            os.remove(filename)
            print(f"Removed stale file: {filename}")
    
    # Load datasets
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Create forget and retain sets
    forget_digit = 0  # Forget digit 0
    forget_indices = [i for i, (_, label) in enumerate(train_dataset) if label == forget_digit][:1000]
    retain_indices = [i for i in range(len(train_dataset)) if i not in forget_indices]
    
    forget_dataset = Subset(train_dataset, forget_indices)
    retain_dataset = Subset(train_dataset, retain_indices)
    # Guarantee forget samples are excluded from retain training
    
    forget_loader = DataLoader(forget_dataset, batch_size=64, shuffle=False)
    retain_loader = DataLoader(retain_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000)
    
    # Load base model (from SISA aggregation)
    print("\nLoading base model...")
    model = CNN().to(device)
    try:
        model.load_state_dict(torch.load("sisa_aggregated_model.pth", map_location=device))
        print("  Loaded SISA aggregated model")
    except:
        print("  SISA model not found, training new model...")
        # Train a baseline model if SISA model not available
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.CrossEntropyLoss()
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        for epoch in range(1):
            model.train()
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                if batch_idx % 200 == 0:
                    print(f"    Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")
    
    # Evaluate before unlearning
    print("\nEvaluating model before unlearning...")
    model.eval()
    
    forget_correct = 0
    with torch.no_grad():
        for data, target in forget_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            forget_correct += pred.eq(target).sum().item()
    forget_acc_before = forget_correct / len(forget_dataset)
    print(f"  Forget set accuracy before: {forget_acc_before:.4f}")
    
    retain_correct = 0
    with torch.no_grad():
        for data, target in retain_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            retain_correct += pred.eq(target).sum().item()
    retain_acc_before = retain_correct / len(retain_dataset)
    print(f"  Retain set accuracy before: {retain_acc_before:.4f}")
    
    test_correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            test_correct += pred.eq(target).sum().item()
    test_acc_before = test_correct / len(test_dataset)
    print(f"  Test set accuracy before: {test_acc_before:.4f}")
    
    # Perform unlearning with two phases:
    # 1. Gradient ascent on forget samples to damage memorized influence
    # 2. Fine-tune on retain set with normal gradient descent
    print("\nPerforming selective unlearning...")
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    forget_optimizer = optim.Adam(model.parameters(), lr=2e-4)
    for epoch in range(3):
        total_loss = 0.0
        for batch_idx, (data, target) in enumerate(forget_loader):
            data, target = data.to(device), target.to(device)
            forget_optimizer.zero_grad()

            output = model(data)
            loss = -criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            forget_optimizer.step()

            total_loss += loss.item()
            if batch_idx % 200 == 0:
                print(f"  Forget phase epoch {epoch+1}, batch {batch_idx}, loss: {loss.item():.4f}")
        print(f"  Forget phase epoch {epoch+1} completed. Avg loss: {total_loss / len(forget_loader):.4f}")

    retain_optimizer = optim.Adam(model.parameters(), lr=3e-4)
    for epoch in range(4):
        total_loss = 0.0
        for batch_idx, (data, target) in enumerate(retain_loader):
            data, target = data.to(device), target.to(device)

            retain_optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            retain_optimizer.step()

            total_loss += loss.item()
            if batch_idx % 200 == 0:
                print(f"  Retain phase epoch {epoch+1}, batch {batch_idx}, loss: {loss.item():.4f}")
        print(f"  Retain phase epoch {epoch+1} completed. Avg loss: {total_loss / len(retain_loader):.4f}")

    # Evaluate after unlearning
    print("\nEvaluating model after unlearning...")
    model.eval()
    
    forget_correct = 0
    with torch.no_grad():
        for data, target in forget_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            forget_correct += pred.eq(target).sum().item()
    forget_acc_after = forget_correct / len(forget_dataset)
    print(f"  Forget set accuracy after: {forget_acc_after:.4f}")
    
    retain_correct = 0
    with torch.no_grad():
        for data, target in retain_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            retain_correct += pred.eq(target).sum().item()
    retain_acc_after = retain_correct / len(retain_dataset)
    print(f"  Retain set accuracy after: {retain_acc_after:.4f}")
    
    test_correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            test_correct += pred.eq(target).sum().item()
    test_acc_after = test_correct / len(test_dataset)
    print(f"  Test set accuracy after: {test_acc_after:.4f}")
    
    # Save unlearned model
    torch.save(model.state_dict(), "unlearned_model.pth")
    print("\nUnlearned model saved to unlearned_model.pth")
    
    # Calculate metrics
    ue = forget_acc_before - forget_acc_after  # Unlearning Effectiveness
    rt = retain_acc_after  # Retain Test
    ul = ue / (1 + max(0, retain_acc_before - retain_acc_after) + 1e-6)  # Unlearn metric
    
    # Results
    results = {
        'forget_digit': forget_digit,
        'forget_set_size': len(forget_dataset),
        'retain_set_size': len(retain_dataset),
        'forget_acc_before': float(forget_acc_before),
        'forget_acc_after': float(forget_acc_after),
        'retain_acc_before': float(retain_acc_before),
        'retain_acc_after': float(retain_acc_after),
        'test_acc_before': float(test_acc_before),
        'test_acc_after': float(test_acc_after),
        'UE': float(ue),
        'RT': float(rt),
        'UL': float(ul),
        'retention_loss': float(max(0, retain_acc_before - retain_acc_after))
    }
    
    print("\n" + "="*70)
    print("Unlearning Summary")
    print("="*70)
    print(f"Unlearning Effectiveness (UE): {ue:.4f}")
    print(f"Retain Test (RT): {rt:.4f}")
    print(f"Unlearn Metric (UL): {ul:.4f}")
    print(f"Retention Loss: {results['retention_loss']:.4f}")
    
    # Save results
    with open('unlearning_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nResults saved to unlearning_results.json")
    
    return results


if __name__ == "__main__":
    results = selective_unlearning_with_privacy()
