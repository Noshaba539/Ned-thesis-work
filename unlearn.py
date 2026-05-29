
import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from model import CNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    './data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    './data',
    train=False,
    transform=transform
)

# Forget digit 0 samples
forget_indices = [i for i, (_, label) in enumerate(train_dataset) if label == 0][:1000]

retain_indices = [i for i in range(len(train_dataset)) if i not in forget_indices]

retain_dataset = Subset(train_dataset, retain_indices)

retain_loader = DataLoader(retain_dataset, batch_size=64, shuffle=True)

test_loader = DataLoader(test_dataset, batch_size=1000)

model = CNN().to(device)

model.load_state_dict(torch.load("mnist_model.pth", map_location=device))

optimizer = optim.Adam(model.parameters(), lr=0.0005)
criterion = torch.nn.CrossEntropyLoss()

print("Starting Selective Unlearning...")

for epoch in range(1):

    model.train()

    for batch_idx, (data, target) in enumerate(retain_loader):

        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()

        output = model(data)

        loss = criterion(output, target)

        loss.backward()

        optimizer.step()

        # DP-inspired noise
        for param in model.parameters():
            param.data += 0.00001 * torch.randn_like(param)

        if batch_idx % 200 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item()}")

correct = 0

model.eval()

with torch.no_grad():
    for data, target in test_loader:

        data, target = data.to(device), target.to(device)

        output = model(data)

        pred = output.argmax(dim=1)

        correct += pred.eq(target).sum().item()

accuracy = correct / len(test_dataset)

print(f"Post-Unlearning Accuracy: {accuracy:.4f}")

torch.save(model.state_dict(), "unlearned_model.pth")

print("Selective Unlearning Completed")
