import json
import os
import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import CNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def remove_stale_artifacts():
    for file_name in ["amnesiac_unlearned_model.pth"]:
        if os.path.exists(file_name):
            os.remove(file_name)
            print(f"Removed stale file: {file_name}")


def create_forget_retain_indices(dataset, forget_label=0, forget_count=1000):
    forget_indices = [i for i, (_, label) in enumerate(dataset) if label == forget_label][:forget_count]
    retain_indices = [i for i in range(len(dataset)) if i not in forget_indices]
    return forget_indices, retain_indices


def make_loader(dataset, indices, batch_size=128, shuffle=True):
    if not indices:
        raise ValueError("No indices provided for DataLoader")
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    return correct / total if total > 0 else 0.0


def train_on_retain(model, loader, epochs=3, lr=0.001):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, (data, target) in enumerate(loader):
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            if batch_idx % 200 == 0:
                print(f"  Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        print(f"  Epoch {epoch+1} completed. Avg Loss: {total_loss / len(loader):.4f}")
    return model


def main():
    print("\n=== Amnesiac Unlearning ===")
    remove_stale_artifacts()

    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)

    forget_indices, retain_indices = create_forget_retain_indices(train_dataset, forget_label=0, forget_count=1000)
    print(f"Forget set size: {len(forget_indices)}  Retain set size: {len(retain_indices)}")

    forget_loader = make_loader(train_dataset, forget_indices, batch_size=128, shuffle=False)
    retain_loader = make_loader(train_dataset, retain_indices, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    model = CNN().to(DEVICE)
    if os.path.exists("sisa_aggregated_model.pth"):
        model.load_state_dict(torch.load("sisa_aggregated_model.pth", map_location=DEVICE))
        print("Loaded SISA aggregated model as starting point.")
    elif os.path.exists("mnist_model.pth"):
        model.load_state_dict(torch.load("mnist_model.pth", map_location=DEVICE))
        print("Loaded mnist_model.pth as starting point.")
    else:
        print("No base model found; training from scratch.")

    forget_before = evaluate(model, forget_loader)
    retain_before = evaluate(model, retain_loader)
    test_before = evaluate(model, test_loader)
    print(f"Before unlearning: forget_acc={forget_before:.4f}, retain_acc={retain_before:.4f}, test_acc={test_before:.4f}")

    print("\nPerforming amnesiac unlearning...")
    criterion = torch.nn.CrossEntropyLoss()

    # Phase 1: gradient ascent on forget set to damage memorized influence
    forget_optimizer = optim.Adam(model.parameters(), lr=2e-4)
    model.train()
    for epoch in range(3):
        total_loss = 0.0
        for batch_idx, (data, target) in enumerate(forget_loader):
            data, target = data.to(DEVICE), target.to(DEVICE)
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

    # Phase 2: fine-tune only on retained data with normal descent
    print("\nFine-tuning on retained data...")
    model = train_on_retain(model, retain_loader, epochs=4, lr=0.001)

    forget_after = evaluate(model, forget_loader)
    retain_after = evaluate(model, retain_loader)
    test_after = evaluate(model, test_loader)
    print(f"After unlearning: forget_acc={forget_after:.4f}, retain_acc={retain_after:.4f}, test_acc={test_after:.4f}")

    ue = forget_before - forget_after
    rt = retain_after
    ul = ue / (1 + max(0.0, retain_before - retain_after) + 1e-6)

    results = {
        'forget_label': 0,
        'forget_set_size': len(forget_indices),
        'retain_set_size': len(retain_indices),
        'forget_acc_before': float(forget_before),
        'forget_acc_after': float(forget_after),
        'retain_acc_before': float(retain_before),
        'retain_acc_after': float(retain_after),
        'test_acc_before': float(test_before),
        'test_acc_after': float(test_after),
        'UE': float(ue),
        'RT': float(rt),
        'UL': float(ul),
    }

    torch.save(model.state_dict(), "amnesiac_unlearned_model.pth")
    print("Saved amnesiac unlearned model to amnesiac_unlearned_model.pth")

    with open('amnesiac_unlearning_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Saved amnesiac_unlearning_results.json")

    return results


if __name__ == '__main__':
    main()
