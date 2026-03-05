import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import timm
from tqdm import tqdm


def setup_model(device):
    print("Instantiating vit_tiny_patch16_224...")
    model = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=100)
    model = model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters in model: {num_params / 1e6:.2g}M")

    return model

def evaluate(model, dataloader, criterion, device):
    """Evaluates the model on the validation set."""
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = val_loss / total
    accuracy = 100. * correct / total
    model.train()
    return avg_loss, accuracy

import time

def main():
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Data Loading (CIFAR-100)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("Loading CIFAR-100 dataset...")
    train_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=True, download=True, transform=transform
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=256, shuffle=True, num_workers=8, prefetch_factor=20, persistent_workers=True, pin_memory=True
    )

    val_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=transform
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=256, shuffle=False, num_workers=2
    )

    # 3. Model Setup (timm - ViT Tiny)
    model = setup_model(device)

    # 4. Optimization Setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    # 5. Training Loop (Continuous Steps)
    total_steps = 1000  # Set an arbitrary limit for the loop
    eval_every = 100

    # Initialize the infinite dataloader iterator
    train_iterator = iter(train_loader)

    print("Starting continuous training loop...")
    model.train()

    running_loss = 0.0
    pbar = tqdm(range(1, total_steps + 1), desc="Training Steps")

    # For timing the entire update loop
    update_times = []

    for step in pbar:
        t0 = time.perf_counter()

        try:
            images, labels = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            images, labels = next(train_iterator)
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        running_loss += loss.item()

        # Update progress bar
        if step % 10 == 0:
            pbar.set_postfix({'loss': running_loss / 10})
            running_loss = 0.0

        # End timer
        t1 = time.perf_counter()
        update_times.append(t1 - t0)

        # Evaluation Step
        if step % eval_every == 0:
            if len(update_times) > 0:
                avg_update = sum(update_times) / len(update_times)
                print(f"[Timing Averages over last {len(update_times)} steps]:")
                print(f" - Update step:   {avg_update*1000:.2f} ms")
                print("----------------------------------------\n")
            # Reset timing for next window
            update_times.clear()

            print(f"\n--- Running Evaluation at Step {step} ---")
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            print(f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc:.2f}%")


    print("Continuous training run finished!")

    # Run a final evaluation before saving checkpoint
    final_val_loss, final_val_acc = evaluate(model, val_loader, criterion, device)
    print(f"[Final Evaluation] Validation Loss: {final_val_loss:.4f} | Validation Accuracy: {final_val_acc:.2f}%")

    # Save checkpoint at the end of training, including final validation accuracy
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'total_steps': total_steps,
        'final_val_loss': final_val_loss,
        'final_val_acc': final_val_acc,
    }
    torch.save(checkpoint, "vit_tiny_cifar100_checkpoint.pth")
    print(f"Checkpoint saved to vit_tiny_cifar100_acc{str(int(final_val_acc))}.pth")

if __name__ == '__main__':
    main()
