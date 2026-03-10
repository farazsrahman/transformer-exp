#!/usr/bin/env python3
"""Load 9 Tiny ImageNet images, run inference with pretrained DeiT-Tiny via timm, show 3x3 grid with true and predicted labels."""

import os
import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import timm
import urllib.request
import zipfile
import ssl
import json
from torchvision.datasets import ImageFolder

def setup_model(device):
    print("Loading pretrained DeiT Tiny model...")
    model = timm.create_model("deit_tiny_patch16_224", pretrained=True)
    model = model.to(device)
    model.eval()
    return model

def setup_data(num_samples, device):
    dataset_dir = "data/tiny-imagenet-200"
    if not os.path.exists(dataset_dir):
        print("Downloading Tiny ImageNet...")
        ssl._create_default_https_context = ssl._create_unverified_context
        url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        urllib.request.urlretrieve(url, "tiny-imagenet-200.zip")
        print("Extracting...")
        with zipfile.ZipFile("tiny-imagenet-200.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
        os.remove("tiny-imagenet-200.zip")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform_plot = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    print("Loading Tiny ImageNet...")
    train_dir = os.path.join(dataset_dir, "train")
    dataset = ImageFolder(train_dir, transform=transform)
    dataset_plot = ImageFolder(train_dir, transform=transform_plot)

    words_file = os.path.join(dataset_dir, "words.txt")
    wnid_to_name = {}
    if os.path.exists(words_file):
        with open(words_file, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    wnid_to_name[parts[0]] = parts[1]
    
    class_names = [wnid_to_name.get(c, c).split(",")[0][:20] for c in dataset.classes]

    # Get IN1K mapping
    url = "https://raw.githubusercontent.com/raghakot/keras-vis/master/resources/imagenet_class_index.json"
    in1k_wnids = []
    in1k_names = []
    try:
        ssl_ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=ssl_ctx) as response:
            class_idx = json.loads(response.read())
            in1k_names = [v[1][:20] for k, v in sorted(class_idx.items(), key=lambda item: int(item[0]))]
            in1k_wnids = [v[0] for k, v in sorted(class_idx.items(), key=lambda item: int(item[0]))]
    except Exception as e:
        print("Failed to get imagenet classes:", e)
        in1k_wnids = ["Unknown"] * 1000
        in1k_names = ["Unknown"] * 1000

    # Pick indices for variety
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    images = torch.stack([dataset[i][0] for i in indices])
    labels = torch.tensor([dataset[i][1] for i in indices])
    plottable_images = torch.stack([dataset_plot[i][0] for i in indices])

    # Let's return the wnids as well so we can compare ImageNet accuracy exactly
    gt_wnids = [dataset.classes[label.item()] for label in labels]

    return images, labels, class_names, plottable_images, gt_wnids, in1k_names, in1k_wnids

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    )

    num_samples = 9
    images, labels, class_names, plottable_images, gt_wnids, in1k_names, in1k_wnids = setup_data(num_samples=num_samples, device=device)
    model = setup_model(device=device)

    with torch.no_grad():
        images_dev = images.to(device)
        logits = model(images_dev)
        preds = logits.argmax(dim=1).cpu()

    # (N, C, H, W) -> (N, H, W, C) for imshow
    plottable_np = np.transpose(plottable_images.numpy(), (0, 2, 3, 1))

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    axes = axes.flatten()
    correct = 0
    for i in range(num_samples):
        axes[i].imshow(plottable_np[i])
        axes[i].axis("off")
        
        gt_name = class_names[labels[i].item()]
        
        pred_idx = preds[i].item()
        pred_name = in1k_names[pred_idx] if pred_idx < len(in1k_names) else f"ID:{pred_idx}"
        pred_wnid = in1k_wnids[pred_idx] if pred_idx < len(in1k_wnids) else "Unknown"
        
        is_correct = (gt_wnids[i] == pred_wnid)
        if is_correct:
            correct += 1
            
        match = "✓" if is_correct else "✗"
        axes[i].set_title(f"True: {gt_name}\nPred: {pred_name} {match}", fontsize=8)
        
    plt.tight_layout()
    plt.show()

    print(f"Accuracy on these 9: {correct}/{num_samples}")

if __name__ == "__main__":
    main()
