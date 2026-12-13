"""PyTorch dataset for KATE-CD pre/post image pairs and binary damage masks."""
import os
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from src.data.dataset import MEAN, STD

class KateCDDataset(Dataset):
    def __init__(self, root, split, train=False):
        self.folder = os.path.join(root, split)
        self.names = sorted(os.listdir(os.path.join(self.folder, "pre")))
        self.train = train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        pre = self.load(os.path.join(self.folder, "pre", name), rgb=True)
        post = self.load(os.path.join(self.folder, "post", name), rgb=True)
        mask = self.load(os.path.join(self.folder, "mask", name), rgb=False)   # 1 = damaged, 0 = undamaged

        # augmentation for training (images are already 512 x 512, so no crop)
        if self.train:
            if random.random() < 0.5:
                pre, post, mask = pre[:, ::-1], post[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                pre, post, mask = pre[::-1, :], post[::-1, :], mask[::-1, :]
            k = random.randint(0, 3)
            pre, post, mask = np.rot90(pre, k), np.rot90(post, k), np.rot90(mask, k)

        pre = self.to_tensor(pre)
        post = self.to_tensor(post)
        mask = torch.from_numpy(mask.copy()).long()
        return pre, post, mask

    # load an image as a numpy array
    def load(self, path, rgb):
        with Image.open(path) as img:
            return np.array(img.convert("RGB") if rgb else img)

    # normalize an image and convert it to a tensor of shape (3, H, W)
    def to_tensor(self, image):
        image = image.astype(np.float32) / 255.0
        image = (image - MEAN) / STD
        image = image.transpose(2, 0, 1)
        return torch.from_numpy(image.copy())