import torch
import cv2
import numpy as np
from model import UNet

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = UNet().to(device)
model.load_state_dict(torch.load("checkpoints/unet_water_segmentation.pth", map_location=device))
model.eval()

# Inference function
def predict(image_path, output_path=None):
    image = cv2.imread(image_path)
    image_resized = cv2.resize(image, (256, 256))
    image_tensor = torch.tensor(image_resized.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0) / 255.0
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        output = model(image_tensor)
        prediction = (output > 0.5).float().cpu().squeeze().numpy() * 255
        prediction = prediction.astype(np.uint8)

    if output_path:
        cv2.imwrite(output_path, prediction)
        print(f"Saved predicted mask to: {output_path}")
    else:
        cv2.imshow("Prediction", prediction)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Example usage
predict("dataset/Water Bodies Dataset/Images/water_body_12.jpg", "predicted_mask.png")
