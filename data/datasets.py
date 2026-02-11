import os, glob
import torch, sys
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import pickle
import numpy as np
import nibabel as nib
import random
import utils

    
class AbdomenMRCT(Dataset):
    def __init__(self, paired_data, unpaired_data, transforms=None):
        """
        Args:
            paired_data: List of paired image dictionaries with 'fixed', 'moving',
                         'fixed_mask', and 'moving_mask' paths.
            unpaired_data: List of unpaired image dictionaries with 'image', 'mask', and 'modality'.
            transforms: Transformations to apply to images and masks.
        """
        self.paired_data = [
            {'fixed': p['fixed'], 'moving': p['moving'], 'fixed_mask': p['fixed_mask'], 'moving_mask': p['moving_mask']}
            for p in paired_data
        ]
        self.unpaired_mri = [{'image': u['image'], 'mask': u['mask']} for u in unpaired_data if u['modality'] == 'MRI']
        self.unpaired_ct = [{'image': u['image'], 'mask': u['mask']} for u in unpaired_data if u['modality'] == 'CT']
        self.transforms = transforms

    def __len__(self):
        # Fixed length for consistent batches
        return 1

    def __getitem__(self, idx):
        # Sample 8 paired images
        paired_samples = random.sample(self.paired_data, 8)
        paired_pairs = []
        for sample in paired_samples:
            fixed = nib.load(sample['fixed']).get_fdata().astype(np.float32)
            moving = nib.load(sample['moving']).get_fdata().astype(np.float32)
            fixed_mask = nib.load(sample['fixed_mask']).get_fdata().astype(np.float32)
            moving_mask = nib.load(sample['moving_mask']).get_fdata().astype(np.float32)

            # Add channel dimension
            fixed = fixed[None, ...]
            moving = moving[None, ...]
            fixed_mask = fixed_mask[None, ...]
            moving_mask = moving_mask[None, ...]

            if self.transforms:
                fixed, moving = self.transforms((fixed, moving))
                fixed_mask, moving_mask = self.transforms((fixed_mask, moving_mask))

            # Normalize images (not masks)
            fixed = (fixed - fixed.min()) / (fixed.max() - fixed.min() + 1e-5)
            moving = (moving - moving.min()) / (moving.max() - moving.min() + 1e-5)

            paired_pairs.append(
                (torch.from_numpy(fixed), torch.from_numpy(moving),
                 torch.from_numpy(fixed_mask), torch.from_numpy(moving_mask))
            )

        # Sample 8 unpaired images (32 MRI and 32 CT)
        unpaired_fixed = random.sample(self.unpaired_mri, 32)
        unpaired_moving = random.sample(self.unpaired_ct, 32)
        unpaired_pairs = []
        for fixed_data, moving_data in zip(unpaired_fixed, unpaired_moving):
            fixed = nib.load(fixed_data['image']).get_fdata().astype(np.float32)
            moving = nib.load(moving_data['image']).get_fdata().astype(np.float32)
            fixed_mask = nib.load(fixed_data['mask']).get_fdata().astype(np.float32)
            moving_mask = nib.load(moving_data['mask']).get_fdata().astype(np.float32)

            # Add channel dimension
            fixed = fixed[None, ...]
            moving = moving[None, ...]
            fixed_mask = fixed_mask[None, ...]
            moving_mask = moving_mask[None, ...]

            if self.transforms:
                fixed, moving = self.transforms((fixed, moving))
                fixed_mask, moving_mask = self.transforms((fixed_mask, moving_mask))

            # Normalize images (not masks)
            fixed = (fixed - fixed.min()) / (fixed.max() - fixed.min() + 1e-5)
            moving = (moving - moving.min()) / (moving.max() - moving.min() + 1e-5)

            unpaired_pairs.append(
                (torch.from_numpy(fixed), torch.from_numpy(moving),
                 torch.from_numpy(fixed_mask), torch.from_numpy(moving_mask))
            )

        # Combine paired and unpaired pairs
        all_pairs = paired_pairs + unpaired_pairs

        return all_pairs

    
class AbdomenMRCTinfer(Dataset):
    def __init__(self, paired_test_data, transforms=None):
        self.paired_test_data = paired_test_data
        self.transforms = transforms

    def __len__(self):
        return len(self.paired_test_data)

    def __getitem__(self, idx):
        item = self.paired_test_data[idx]
        
        fixed_img = nib.load(item['fixed']).get_fdata().astype(np.float32)
        moving_img = nib.load(item['moving']).get_fdata().astype(np.float32)
        fixed_img_mask = nib.load(item['fixed_mask']).get_fdata().astype(np.float32)
        moving_img_mask = nib.load(item['moving_mask']).get_fdata().astype(np.float32)

        # Add channel dimension
        fixed_img, moving_img = fixed_img[None, ...], moving_img[None, ...]
        fixed_img_mask, moving_img_mask = fixed_img_mask[None, ...], moving_img_mask[None, ...]

        if self.transforms:
            fixed_img, moving_img = self.transforms([fixed_img, moving_img])
            fixed_img_mask, moving_img_mask = self.transforms([fixed_img_mask, moving_img_mask])

        fixed_img = (fixed_img - fixed_img.min()) / (fixed_img.max() - fixed_img.min() + 1e-5).astype(np.float32)
        moving_img = (moving_img - moving_img.min()) / (moving_img.max() - moving_img.min() + 1e-5).astype(np.float32)

        return (
            torch.from_numpy(fixed_img),
            torch.from_numpy(moving_img),
            torch.from_numpy(fixed_img_mask),
            torch.from_numpy(moving_img_mask)
        )

class LPBABrainDatasetS2S(Dataset):
    def __init__(self, data_path, transforms, num_neg_samples=3):
        """
        Args:
            data_path: List of file paths for the dataset.
            transforms: Transformations to be applied to the data.
            num_neg_samples: Number of negative samples to include for each item.
        """
        self.paths = data_path
        self.transforms = transforms
        self.num_neg_samples = num_neg_samples  # Number of negative samples

    def one_hot(self, img, C):
        out = np.zeros((C, img.shape[1], img.shape[2], img.shape[3]))
        for i in range(C):
            out[i, ...] = img == i
        return out

    def __getitem__(self, index):
        # Main pair: x and y
        x_index = index // (len(self.paths) - 1)
        s = index % (len(self.paths) - 1)
        y_index = s + 1 if s >= x_index else s

        path_x = self.paths[x_index]
        path_y = self.paths[y_index]
        x, x_seg = utils.pkload(path_x)
        y, y_seg = utils.pkload(path_y)

        x, y = x[None, ...], y[None, ...]
        x_seg, y_seg = x_seg[None, ...], y_seg[None, ...]

        x, x_seg = self.transforms([x, x_seg])
        y, y_seg = self.transforms([y, y_seg])

        x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
        x_seg, y_seg = np.ascontiguousarray(x_seg), np.ascontiguousarray(y_seg)

        x, y = torch.from_numpy(x), torch.from_numpy(y)
        x_seg, y_seg = torch.from_numpy(x_seg), torch.from_numpy(y_seg)

        # Generate multiple random negative samples
        neg_samples = []
        for _ in range(self.num_neg_samples):
            random_index = random.randint(0, len(self.paths) - 1)
            # Ensure the negative sample is not the same as x or y
            while random_index == x_index or random_index == y_index:
                random_index = random.randint(0, len(self.paths) - 1)

            path_y_neg = self.paths[random_index]
            _, y_seg_neg = utils.pkload(path_y_neg)
            y_seg_neg = y_seg_neg[None, ...]
            y_seg_neg = self.transforms(y_seg_neg)
            y_seg_neg = np.ascontiguousarray(y_seg_neg)
            y_seg_neg = torch.from_numpy(y_seg_neg)

            neg_samples.append(y_seg_neg)

        # Stack all negative samples
        y_neg = torch.stack(neg_samples)

        return [[x, y, x_seg, y_seg, y_neg]]

    def __len__(self):
        return len(self.paths) * (len(self.paths) - 1)

class LPBABrainInferDatasetS2S(Dataset):
    def __init__(self, data_path, transforms):
        self.paths = data_path
        self.transforms = transforms

    def one_hot(self, img, C):
        out = np.zeros((C, img.shape[1], img.shape[2], img.shape[3]))
        for i in range(C):
            out[i,...] = img == i
        return out

    def __getitem__(self, index):
        x_index = index//(len(self.paths)-1)
        s = index%(len(self.paths)-1)
        y_index = s+1 if s >= x_index else s
        path_x = self.paths[x_index]
        path_y = self.paths[y_index]
        x, x_seg = utils.pkload(path_x)
        y, y_seg = utils.pkload(path_y)
        x, y = x[None, ...], y[None, ...]
        x_seg, y_seg= x_seg[None, ...], y_seg[None, ...]
        x, x_seg = self.transforms([x, x_seg])
        y, y_seg = self.transforms([y, y_seg])
        x = np.ascontiguousarray(x) # [Bsize,channelsHeight,,Width,Depth]
        y = np.ascontiguousarray(y)
        x_seg = np.ascontiguousarray(x_seg)  # [Bsize,channelsHeight,,Width,Depth]
        y_seg = np.ascontiguousarray(y_seg)
        x, y, x_seg, y_seg = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(x_seg), torch.from_numpy(y_seg)

        return [x, y, x_seg, y_seg]

    def __len__(self):
        return len(self.paths)*(len(self.paths)-1)


class LPBABrainHalfDatasetS2S(Dataset):
    def __init__(self, data_path, transforms):
        self.paths = data_path
        self.transforms = transforms

    def one_hot(self, img, C):
        out = np.zeros((C, img.shape[1], img.shape[2], img.shape[3]))
        for i in range(C):
            out[i,...] = img == i
        return out
    def half_pair(self,pair):
        return pair[0][::2,::2,::2], pair[1][::2,::2,::2]

    def __getitem__(self, index):
        x_index = index // (len(self.paths) - 1)
        s = index % (len(self.paths) - 1)
        y_index = s + 1 if s >= x_index else s
        path_x = self.paths[x_index]
        path_y = self.paths[y_index]
        x, x_seg = self.half_pair(utils.pkload(path_x))
        y, y_seg = self.half_pair(utils.pkload(path_y))
        x, y = x[None, ...], y[None, ...]
        x, y = self.transforms([x, y])
        x = np.ascontiguousarray(x)# [Bsize,channelsHeight,,Width,Depth]
        y = np.ascontiguousarray(y)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        return x, y

    def __len__(self):
        return len(self.paths)*(len(self.paths)-1)


class LPBABrainHalfInferDatasetS2S(Dataset):
    def __init__(self, data_path, transforms):
        self.paths = data_path
        self.transforms = transforms

    def one_hot(self, img, C):
        out = np.zeros((C, img.shape[1], img.shape[2], img.shape[3]))
        for i in range(C):
            out[i,...] = img == i
        return out
    def half_pair(self,pair):
        return pair[0][::2,::2,::2], pair[1][::2,::2,::2]
    def __getitem__(self, index):
        x_index = index//(len(self.paths)-1)
        s = index%(len(self.paths)-1)
        y_index = s+1 if s >= x_index else s
        path_x = self.paths[x_index]
        path_y = self.paths[y_index]
        x, x_seg = self.half_pair(utils.pkload(path_x))
        y, y_seg = self.half_pair(utils.pkload(path_y))
        x, y = x[None, ...], y[None, ...]
        x_seg, y_seg= x_seg[None, ...], y_seg[None, ...]
        x, x_seg = self.transforms([x, x_seg])
        y, y_seg = self.transforms([y, y_seg])
        x = np.ascontiguousarray(x)# [Bsize,channelsHeight,,Width,Depth]
        y = np.ascontiguousarray(y)
        x_seg = np.ascontiguousarray(x_seg)  # [Bsize,channelsHeight,,Width,Depth]
        y_seg = np.ascontiguousarray(y_seg)
        x, y, x_seg, y_seg = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(x_seg), torch.from_numpy(y_seg)
        return x, y, x_seg, y_seg

    def __len__(self):
        return len(self.paths)*(len(self.paths)-1)