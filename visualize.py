import torch
import matplotlib.pyplot as plt

from dataset import WaterBodiesDataset
from model import UNet

from torch.utils.data import DataLoader

# Paths
images_dir = r"dataset\Water Bodies Dataset\Images"
masks_dir = r"dataset\Water Bodies Dataset\Masks"

checkpoint_path = "checkpoints/unet_water_segmentation.pth"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset and dataloader
val_dataset = WaterBodiesDataset(images_dir, masks_dir, size=(256, 256))
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)

# Load model
model = UNet().to(device)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()

# Visualize predictions
def visualize_predictions(model, loader):
    images, masks = next(iter(loader))
    images, masks = images.to(device), masks.to(device)

    with torch.no_grad():
        outputs = model(images)
        preds = (outputs > 0.5).float()

    for i in range(min(4, len(images))):
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(images[i].permute(1, 2, 0).cpu().numpy())
        ax[0].set_title("Image")
        ax[1].imshow(masks[i][0].cpu(), cmap='gray')
        ax[1].set_title("Ground Truth")
        ax[2].imshow(preds[i][0].cpu(), cmap='gray')
        ax[2].set_title("Prediction")
        for a in ax:
            a.axis('off')
        plt.tight_layout()
        plt.show()

# Run visualization
visualize_predictions(model, val_loader)
