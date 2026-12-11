import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F1
import random
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from torchvision.transforms.functional import InterpolationMode

class MultiViewDataInjector(object):
    """Generate multiple views for each tensor in the dataset while keeping the shape unchanged and ensuring similarity."""

    def __init__(self):
        """
        Args:
            transform_list (list): A list of transformation pipelines.
            Each pipeline is applied to generate a new view of the image tensor.
        """
        # color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        self.transform = transforms.Compose([
            transforms.Lambda(lambda x: F1.rotate(
                x,
                angle=random.choice([0, 90, 180, 270]),
                interpolation=InterpolationMode.BILINEAR  # 使用 InterpolationMode 枚举成员
            )),
            transforms.Lambda(lambda x: F1.hflip(x) if random.random() < 0.5 else x),
            transforms.RandomApply([transforms.GaussianBlur((3, 3), (0.1, 2.0))], p=0.5),
            transforms.RandomGrayscale(p=0.2),
            transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.01),
])

    def __call__(self, sample):
        """
        Args:
            sample (Tensor): The input image tensor.

        Returns:
            tuple: A tuple containing multiple transformed versions of the input image tensor.
        """
        view = self.transform(sample)
        return view