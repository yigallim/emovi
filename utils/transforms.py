import torch
from torchvision import transforms
from utils.constant import IMG_SIZE

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.9, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
    transforms.RandomAffine(degrees=10, translate=(0.03, 0.03), scale=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    mean_t = torch.tensor(mean, device=tensor.device, dtype=tensor.dtype)
    std_t = torch.tensor(std, device=tensor.device, dtype=tensor.dtype)

    if tensor.dim() == 3:  # (C, H, W)
        mean_t = mean_t[:, None, None]
        std_t = std_t[:, None, None]
    elif tensor.dim() == 4:  # (B, C, H, W)
        mean_t = mean_t[None, :, None, None]
        std_t = std_t[None, :, None, None]
    else:
        raise ValueError(f"Unsupported tensor shape {tensor.shape}; expected (C,H,W) or (B,C,H,W)")

    return tensor * std_t + mean_t