import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import WaterBodiesDataset
from model import UNet
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os

# Paths
images_dir = r"dataset\Water Bodies Dataset\Images"
masks_dir = r"dataset\Water Bodies Dataset\Masks"

# Device (CPU mode)
device = torch.device("cpu")

# Dataset
dataset = WaterBodiesDataset(images_dir, masks_dir, size=(256, 256))
from torch.utils.data import Subset
import random

total_size = len(dataset)
half_size = total_size // 2
indices = random.sample(range(total_size), half_size)
dataset = Subset(dataset, indices)

# Train-validation split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

# DataLoaders with lower batch size for CPU
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)
val_loader = DataLoader(val_set, batch_size=2)

# Model
model = UNet().to(device)

# Loss function
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCELoss()

    def forward(self, preds, targets):
        bce_loss = self.bce(preds, targets)
        smooth = 1e-6
        intersection = (preds * targets).sum(dim=(1, 2, 3))
        dice_loss = 1 - (2 * intersection + smooth) / (
            preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + smooth
        )
        return 0.5 * bce_loss + 0.5 * dice_loss.mean()

criterion = BCEDiceLoss()
optimizer = optim.Adam(model.parameters(), lr=3e-4)
scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

# Early Stopping
class EarlyStopping:
    def __init__(self, patience=5, delta=0.001):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta

    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0

early_stopper = EarlyStopping(patience=7)

# Evaluation
def evaluate(model, val_loader):
    model.eval()
    total_iou = 0
    total_dice = 0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            preds = (outputs > 0.5).float()

            intersection = (preds * masks).sum(dim=(1, 2, 3))
            union = ((preds + masks) > 0).sum(dim=(1, 2, 3))
            dice = (2 * intersection) / (
                preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + 1e-6
            )

            total_iou += (intersection / union).mean().item()
            total_dice += dice.mean().item()

    return total_iou / len(val_loader), total_dice / len(val_loader)

# Training Loop
num_epochs = 15
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0

    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    val_iou, val_dice = evaluate(model, val_loader)
    scheduler.step(val_dice)

    print(f"Epoch {epoch+1}/{num_epochs} | Loss: {epoch_loss:.4f} | Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f}")

    if early_stopper(val_dice):
        print("Early stopping triggered.")
        break

# Save model
os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), "checkpoints/unet_water_segmentation.pth")
print("Model saved to checkpoints/unet_water_segmentation.pth")
