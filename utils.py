import math
import numpy as np
import torch.nn.functional as F
import torch, sys
from torch import nn
import pystrum.pynd.ndutils as nd
import random
import glob
import os
import nibabel as nib
import pickle

def pkload(fname):
    with open(fname, 'rb') as f:
        return pickle.load(f)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.vals = []
        self.std = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.vals.append(val)
        self.std = np.std(self.vals)


class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer
    """

    def __init__(self, size, mode='bilinear'):
        super().__init__()

        self.mode = mode

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor).cuda()

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the model files are way bigger
        # than they need to be. so far, there does not appear to be an elegant solution.
        # see: https://discuss.pytorch.org/t/how-to-register-buffer-without-polluting-state-dict
        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return F.grid_sample(src, new_locs, align_corners=True, mode=self.mode)

class register_model(nn.Module):
    def __init__(self, img_size=(64, 256, 256), mode='bilinear'):
        super(register_model, self).__init__()
        self.spatial_trans = SpatialTransformer(img_size, mode)

    def forward(self, x):
        img = x[0].cuda()
        flow = x[1].cuda()
        out = self.spatial_trans(img, flow)
        return out


def dice_val_VOI(y_pred,y_true,VOI_lbls):
    pred = y_pred.detach().cpu().numpy()[0, 0, ...]
    true = y_true.detach().cpu().numpy()[0, 0, ...]
    DSCs = np.zeros((len(VOI_lbls), 1))
    idx = 0
    for i in VOI_lbls:
        pred_i = pred == i
        true_i = true == i
        intersection = pred_i * true_i
        intersection = np.sum(intersection)
        union = np.sum(pred_i) + np.sum(true_i)
        dsc = (2.*intersection) / (union + 1e-5)
        DSCs[idx] =dsc
        idx += 1
    return np.mean(DSCs)

def jacobian_determinant_vxm(disp):
    """
    jacobian determinant of a displacement field.
    NB: to compute the spatial gradients, we use np.gradient.
    Parameters:
        disp: 2D or 3D displacement field of size [*vol_shape, nb_dims],
              where vol_shape is of len nb_dims
    Returns:
        jacobian determinant (scalar)
    """

    # check inputs
    disp = disp.transpose(1, 2, 3, 0)
    volshape = disp.shape[:-1]
    nb_dims = len(volshape)
    assert len(volshape) in (2, 3), 'flow has to be 2D or 3D'

    # compute grid
    grid_lst = nd.volsize2ndgrid(volshape)
    grid = np.stack(grid_lst, len(volshape))

    # compute gradients
    J = np.gradient(disp + grid)

    # 3D glow
    if nb_dims == 3:
        dx = J[0]
        dy = J[1]
        dz = J[2]

        # compute jacobian components
        Jdet0 = dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
        Jdet1 = dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
        Jdet2 = dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])

        return Jdet0 - Jdet1 + Jdet2

    else:  # must be 2

        dfdx = J[0]
        dfdy = J[1]

        return dfdx[..., 0] * dfdy[..., 1] - dfdy[..., 0] * dfdx[..., 1]
    
import torch

def remove_patches(
    img,
    patch_size_range=(8, 32),
    num_patches_range=(1, 10),
    add_noise=False,
):
    """
    Removes patches from an image with random size and count, supporting non-overlapping patches,
    Gaussian noise replacement, and adaptive placement.

    Args:
        img (torch.Tensor): Input image of shape (B, C, D, H, W).
        patch_size_range (tuple): Range of patch sizes (min, max).
        num_patches_range (tuple): Range of number of patches (min, max).
        add_noise (bool): If True, replace patches with Gaussian noise.
        adaptive (bool): If True, prioritize high-gradient regions for patch placement.

    Returns:
        torch.Tensor: Modified image with patches removed or corrupted with noise.
        torch.Tensor: Binary mask indicating valid areas (1 = valid, 0 = removed).
    """
    mask = torch.ones_like(img)  # Initialize mask with all areas valid (1s)
    img_shape = img.size()

    # Randomize the number of patches to remove
    num_patches = random.randint(*num_patches_range)

    patches_removed = 0
    while patches_removed < num_patches:
        # Randomize patch size for each patch
        patch_size = random.randint(*patch_size_range)

        # Random placement
        x = random.randint(0, img_shape[2] - patch_size)
        y = random.randint(0, img_shape[3] - patch_size)
        z = random.randint(0, img_shape[4] - patch_size)

        # Ensure the selected patch is non-overlapping
        if mask[:, :, x:x + patch_size, y:y + patch_size, z:z + patch_size].sum() == patch_size ** 3:
            # Remove or replace the patch
            if add_noise:
                noise = torch.randn_like(img[:, :, x:x + patch_size, y:y + patch_size, z:z + patch_size])
                img[:, :, x:x + patch_size, y:y + patch_size, z:z + patch_size] = noise
            else:
                img[:, :, x:x + patch_size, y:y + patch_size, z:z + patch_size] = 0

            # Update mask
            mask[:, :, x:x + patch_size, y:y + patch_size, z:z + patch_size] = 0

            patches_removed += 1

    return img, mask


def generate_paired_and_unpaired_data(imagesTr_path, masksTr_path):
    # Step 1: Generate paired_data
    paired_data = []
    
    # Identify paired images by shared basename
    all_images = sorted(glob.glob(os.path.join(imagesTr_path, '*.nii.gz')))
    mri_files = {f for f in all_images if f.endswith('_0000.nii.gz')}
    ct_files = {f for f in all_images if f.endswith('_0001.nii.gz')}
    
    # Match MRI and CT images by basename
    for mri_path in mri_files:
        basename = os.path.basename(mri_path).rsplit('_', 1)[0]
        ct_path = os.path.join(imagesTr_path, f"{basename}_0001.nii.gz")
        if ct_path in ct_files:
            mri_mask = os.path.join(masksTr_path, f"{basename}_0000.nii.gz")
            ct_mask = os.path.join(masksTr_path, f"{basename}_0001.nii.gz")
            paired_data.append({
                'fixed': mri_path,
                'moving': ct_path,
                'fixed_mask': mri_mask,
                'moving_mask': ct_mask
            })
    
    # Step 2: Generate unpaired_data for MRI and CT images without pairs
    unpaired_data = []
    
    # Add unpaired MRI images and their corresponding masks
    for mri_path in mri_files - {p['fixed'] for p in paired_data}:
        basename = os.path.basename(mri_path).rsplit('_', 1)[0]
        mri_mask = os.path.join(masksTr_path, f"{basename}_0000.nii.gz")
        unpaired_data.append({'image': mri_path, 'mask': mri_mask, 'modality': 'MRI'})
    
    # Add unpaired CT images and their corresponding masks
    for ct_path in ct_files - {p['moving'] for p in paired_data}:
        basename = os.path.basename(ct_path).rsplit('_', 1)[0]
        ct_mask = os.path.join(masksTr_path, f"{basename}_0001.nii.gz")
        unpaired_data.append({'image': ct_path, 'mask': ct_mask, 'modality': 'CT'})

    return paired_data, unpaired_data

def load_segmentation_map(file_path):
    """
    Loads a segmentation map from a file using nibabel and converts it to an integer NumPy array.
    
    Args:
        file_path (str): Path to the segmentation map file (e.g., .nii, .nii.gz).
    
    Returns:
        np.ndarray: Segmentation map as a NumPy array with integer data type.
    """
    # Load the segmentation map using nibabel
    segmentation_map = nib.load(file_path).get_fdata()
    
    # Convert the map to integer format, as segmentation maps are categorical by nature
    segmentation_map = segmentation_map.astype(np.int32)
    
    return segmentation_map