import torch
import torchvision
import os
from dataset import WaterBodiesDataset
from torch.utils.data import DataLoader

def save_checkpoint(state, filename="checkpoints/unet_checkpoint.pth.tar"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    print("Saving checkpoint")
    torch.save(state, filename)

def load_checkpoint(checkpoint_path, model):
    print("Loading checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint["state_dict"])

def get_loaders(
    images_dir,
    masks_dir,
    batch_size=2,
    size=(256, 256),
    num_workers=0,
    pin_memory=False,
    split_ratio=0.8
):
    dataset = WaterBodiesDataset(images_dir, masks_dir, size)
    total_size = len(dataset)
    train_size = int(split_ratio * total_size)
    val_size = total_size - train_size

    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader

def check_accuracy(loader, model, device="cpu"):
    num_correct = 0
    num_pixels = 0
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            preds = model(x)
            preds = (preds > 0.5).float()

            num_correct += (preds == y).sum().item()
            num_pixels += torch.numel(preds)

            intersection = (preds * y).sum().item()
            union = preds.sum().item() + y.sum().item()
            dice_score += (2 * intersection) / (union + 1e-8)

    print(f"Accuracy: {100 * num_correct / num_pixels:.2f}%")
    print(f"Mean Dice Score: {dice_score / len(loader):.4f}")

    model.train()

def save_predictions_as_images(loader, model, folder="predictions/", device="cpu"):
    os.makedirs(folder, exist_ok=True)
    model.eval()

    for idx, (x, _) in enumerate(loader):
        x = x.to(device)
        with torch.no_grad():
            preds = model(x)
            preds = (preds > 0.5).float()

        torchvision.utils.save_image(preds, f"{folder}/pred_{idx}.png")

    model.train()
