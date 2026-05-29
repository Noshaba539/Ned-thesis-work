import json
import math
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import CNN

DATA_DIR = './data'
MODEL_DIR = './sisa_models'
METRICS_FILE = 'metrics.json'
SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_data_loaders(dataset, indices, batch_size, shuffle=True):
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def split_shards_and_slices(num_samples, n_shards, n_slices):
    indices = list(range(num_samples))
    random.shuffle(indices)
    shard_size = math.ceil(num_samples / n_shards)
    shard_slices = []

    for shard_id in range(n_shards):
        start = shard_id * shard_size
        end = min(start + shard_size, num_samples)
        shard_indices = indices[start:end]
        slice_size = math.ceil(len(shard_indices) / n_slices)
        shard_slices.append([
            shard_indices[i:i + slice_size]
            for i in range(0, len(shard_indices), slice_size)
        ])

    return shard_slices


def dp_step(model: nn.Module, optimizer: optim.Optimizer, clip_norm: float, noise_multiplier: float, batch_size: int):
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

    for param in model.parameters():
        if param.grad is None:
            continue
        noise = torch.randn_like(param.grad) * (noise_multiplier * clip_norm)
        param.grad += noise / float(batch_size)

    optimizer.step()


def train_model(model, loader, device, criterion, optimizer, epochs=3, dp_enabled=False, clip_norm=1.0, noise_multiplier=0.2):
    model.train()
    for epoch in range(epochs):
        for batch_idx, (data, target) in enumerate(loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()

            if dp_enabled:
                dp_step(model, optimizer, clip_norm, noise_multiplier, loader.batch_size)
            else:
                optimizer.step()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs}  Batch {batch_idx}  Loss {loss.item():.4f}")


def ensemble_predict(models, data, device):
    with torch.no_grad():
        all_probs = None
        for model in models:
            model.eval()
            output = model(data.to(device))
            probs = F.softmax(output, dim=1)
            all_probs = probs if all_probs is None else all_probs + probs

        return all_probs / len(models)


def evaluate_ensemble(models, loader, device):
    correct = 0
    total = 0

    for data, target in loader:
        probs = ensemble_predict(models, data, device)
        pred = probs.argmax(dim=1)
        correct += pred.eq(target.to(device)).sum().item()
        total += target.size(0)

    return correct / total


def evaluate_models_shards(shard_models, loader, device):
    accuracies = []
    for shard_id, models in enumerate(shard_models):
        acc = evaluate_ensemble(models, loader, device)
        accuracies.append(acc)
        print(f"Shard {shard_id + 1} accuracy: {acc:.4f}")
    return accuracies


def compute_metrics(before_forget, after_forget, retain_before, retain_after):
    ue = max(0.0, before_forget - after_forget)
    rt = max(0.0, 1.0 - abs(retain_before - retain_after))
    ul = ue * rt
    return {
        'forget_accuracy_before': before_forget,
        'forget_accuracy_after': after_forget,
        'retain_accuracy_before': retain_before,
        'retain_accuracy_after': retain_after,
        'UE': ue,
        'RT': rt,
        'UL': ul,
    }


def membership_inference(models, train_dataset, test_dataset, forget_indices, device, sample_size=1000):
    retain_indices = [i for i in range(len(train_dataset)) if i not in forget_indices]
    random.shuffle(retain_indices)
    nonmember_indices = list(range(len(test_dataset)))
    random.shuffle(nonmember_indices)

    member_indices = retain_indices[:sample_size]
    nonmember_indices = nonmember_indices[:sample_size]

    member_loader = create_data_loaders(train_dataset, member_indices, batch_size=128, shuffle=False)
    nonmember_loader = create_data_loaders(test_dataset, nonmember_indices, batch_size=128, shuffle=False)

    scores = []
    labels = []
    for loader, label in [(member_loader, 1), (nonmember_loader, 0)]:
        for data, _ in loader:
            probs = ensemble_predict(models, data, device)
            max_score, _ = probs.max(dim=1)
            scores.extend(max_score.cpu().tolist())
            labels.extend([label] * data.size(0))

    thresholds = np.linspace(0.0, 1.0, 101)
    best_accuracy = 0.0
    best_threshold = 0.5
    labels = np.array(labels, dtype=np.int32)
    scores = np.array(scores, dtype=np.float32)

    for threshold in thresholds:
        predictions = (scores >= threshold).astype(np.int32)
        accuracy = (predictions == labels).mean()
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    auc = float(roc_auc_score(labels, scores))
    return {
        'mia_accuracy': best_accuracy,
        'mia_auc': auc,
        'mia_threshold': best_threshold,
    }


def save_models(shard_models):
    os.makedirs(MODEL_DIR, exist_ok=True)
    for shard_id, slice_models in enumerate(shard_models):
        for slice_id, model in enumerate(slice_models):
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, f'shard_{shard_id}_slice_{slice_id}.pth'))


def load_models(n_shards, n_slices, device):
    shard_models = []
    for shard_id in range(n_shards):
        slice_models = []
        for slice_id in range(n_slices):
            path = os.path.join(MODEL_DIR, f'shard_{shard_id}_slice_{slice_id}.pth')
            model = CNN().to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            slice_models.append(model)
        shard_models.append(slice_models)
    return shard_models


def run_sisa_training(device, train_dataset, test_dataset, n_shards=2, n_slices=2, epochs_per_slice=3, dp_noise=0.2):
    print('Building shard/slice splits...')
    shard_slices = split_shards_and_slices(len(train_dataset), n_shards, n_slices)
    shard_models = []
    slice_indices_map = []

    for shard_id, slice_indices in enumerate(shard_slices):
        print(f'--- Training shard {shard_id + 1}/{n_shards} ---')
        slice_models = []
        slice_indices_map.append(slice_indices)

        for slice_id, indices in enumerate(slice_indices):
            print(f'Training slice {slice_id + 1}/{len(slice_indices)} for shard {shard_id + 1}...')
            model = CNN().to(device)
            loader = create_data_loaders(train_dataset, indices, batch_size=128, shuffle=True)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            train_model(
                model,
                loader,
                device,
                criterion,
                optimizer,
                epochs=epochs_per_slice,
                dp_enabled=True,
                clip_norm=1.0,
                noise_multiplier=dp_noise,
            )
            slice_models.append(model)

        shard_models.append(slice_models)

    all_models = [model for slice_models in shard_models for model in slice_models]
    save_models(shard_models)
    print('Saved SISA model weights.')

    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    shard_accuracies = evaluate_models_shards(shard_models, test_loader, device)
    full_accuracy = evaluate_ensemble(all_models, test_loader, device)
    print(f'Aggregated SISA accuracy: {full_accuracy:.4f}')

    return shard_slices, shard_models, full_accuracy, shard_accuracies


def run_selective_unlearning(device, train_dataset, test_dataset, shard_slices, shard_models, forget_label=0, forget_count=1000, epochs=2):
    forget_indices = [i for i, (_, label) in enumerate(train_dataset) if label == forget_label][:forget_count]
    retain_indices = [i for i in range(len(train_dataset)) if i not in forget_indices]
    print(f'Removing {len(forget_indices)} forget samples from retraining data...')

    all_models = [model for slice_models in shard_models for model in slice_models]
    forget_loader = create_data_loaders(train_dataset, forget_indices, batch_size=128, shuffle=False)
    retain_loader = create_data_loaders(train_dataset, retain_indices, batch_size=128, shuffle=False)

    pre_forget_acc = evaluate_ensemble(all_models, forget_loader, device)
    pre_retain_acc = evaluate_ensemble(all_models, retain_loader, device)
    print(f'Pre-unlearning forget accuracy: {pre_forget_acc:.4f}')
    print(f'Pre-unlearning retain accuracy: {pre_retain_acc:.4f}')

    shard_accuracies_before = evaluate_models_shards(shard_models, DataLoader(test_dataset, batch_size=1000, shuffle=False), device)
    print('Completed before-unlearning shard evaluation.')

    for shard_id, slice_models in enumerate(shard_models):
        for slice_id, indices in enumerate(shard_slices[shard_id]):
            affected_forget = [i for i in indices if i in forget_indices]
            if not affected_forget:
                continue

            new_indices = [i for i in indices if i not in forget_indices]
            if not new_indices:
                continue

            print(f'Retraining shard {shard_id + 1} slice {slice_id + 1} without forget samples...')
            model = CNN().to(device)
            loader = create_data_loaders(train_dataset, new_indices, batch_size=128, shuffle=True)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            train_model(
                model,
                loader,
                device,
                criterion,
                optimizer,
                epochs=epochs,
                dp_enabled=False,
            )
            shard_models[shard_id][slice_id] = model

    save_models(shard_models)
    all_models = [model for slice_models in shard_models for model in slice_models]
    post_forget_acc = evaluate_ensemble(all_models, forget_loader, device)
    post_retain_acc = evaluate_ensemble(all_models, retain_loader, device)
    print(f'Post-unlearning forget accuracy: {post_forget_acc:.4f}')
    print(f'Post-unlearning retain accuracy: {post_retain_acc:.4f}')

    shard_accuracies_after = evaluate_models_shards(shard_models, DataLoader(test_dataset, batch_size=1000, shuffle=False), device)
    aggregated_accuracy_after = evaluate_ensemble(all_models, DataLoader(test_dataset, batch_size=1000, shuffle=False), device)
    print(f'Post-unlearning aggregated accuracy: {aggregated_accuracy_after:.4f}')

    metrics = compute_metrics(pre_forget_acc, post_forget_acc, pre_retain_acc, post_retain_acc)
    metrics['shard_accuracies_before'] = [float(a) for a in shard_accuracies_before]
    metrics['shard_accuracies_after'] = [float(a) for a in shard_accuracies_after]
    metrics['aggregated_accuracy_after'] = float(aggregated_accuracy_after)
    metrics['privacy'] = membership_inference(all_models, train_dataset, test_dataset, forget_indices, device)

    with open(METRICS_FILE, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f'Saved evaluation metrics to {METRICS_FILE}.')
    return metrics


def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transforms.ToTensor())
    test_dataset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transforms.ToTensor())

    n_shards = 2
    n_slices = 2
    epochs_per_slice = 3
    dp_noise = 0.2

    shard_slices, shard_models, agg_acc, shard_accs = run_sisa_training(
        device,
        train_dataset,
        test_dataset,
        n_shards=n_shards,
        n_slices=n_slices,
        epochs_per_slice=epochs_per_slice,
        dp_noise=dp_noise,
    )

    metrics = run_selective_unlearning(
        device,
        train_dataset,
        test_dataset,
        shard_slices,
        shard_models,
        forget_label=0,
        forget_count=1000,
        epochs=2,
    )

    metrics['aggregated_accuracy_before'] = float(agg_acc)
    metrics['shard_accuracies_before'] = [float(acc) for acc in shard_accs]

    with open(METRICS_FILE, 'w') as f:
        json.dump(metrics, f, indent=2)

    print('Pipeline complete.')

if __name__ == '__main__':
    main()
