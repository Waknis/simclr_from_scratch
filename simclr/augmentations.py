from __future__ import annotations
from torchvision import transforms

def get_simclr_transform(s: float = 1.0, blur_prob: float = 0.5, solarize_prob: float = 0.0):
    color_jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    aug = [
        transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([color_jitter], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ]
    if blur_prob > 0:
        aug.insert(4, transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)))
    if solarize_prob > 0:
        aug.insert(5, transforms.RandomSolarize(threshold=128))
    return transforms.Compose(aug)

class TwoCropTransform:
    def __init__(self, base_transform):
        self.base_transform = base_transform
    def __call__(self, x):
        q = self.base_transform(x)
        k = self.base_transform(x)
        return q, k
