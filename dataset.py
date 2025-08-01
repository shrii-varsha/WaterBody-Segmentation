import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class WaterBodiesDataset(Dataset):
    def __init__(self, images_dir, masks_dir, size=(256, 256)):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.size = size
        self.image_filenames = sorted(os.listdir(images_dir))

        # Define transform with augmentations
        self.transform = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.3),
    A.Affine(translate_percent=0.05, scale=1.0, rotate=(-15, 15), p=0.5),
    A.Normalize(),
    ToTensorV2()
])


    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        image_path = os.path.join(self.images_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.masks_dir, self.image_filenames[idx])  # assumes same filename

        # Read image and mask
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Apply transform
        augmented = self.transform(image=image, mask=mask)
        image = augmented['image']  
        mask = augmented['mask'].unsqueeze(0).float() / 255.0 

        return image, mask
