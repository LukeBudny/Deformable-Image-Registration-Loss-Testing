import torch
import torch.nn.functional as F
import numpy as np
import math

class Grad3d(torch.nn.Module):
    """
    N-D gradient loss.
    """

    def __init__(self, penalty='l1', loss_mult=None):
        super(Grad3d, self).__init__()
        self.penalty = penalty
        self.loss_mult = loss_mult

    def forward(self, y_pred, y_true):
        dy = torch.abs(y_pred[:, :, 1:, :, :] - y_pred[:, :, :-1, :, :])
        dx = torch.abs(y_pred[:, :, :, 1:, :] - y_pred[:, :, :, :-1, :])
        dz = torch.abs(y_pred[:, :, :, :, 1:] - y_pred[:, :, :, :, :-1])

        if self.penalty == 'l2':
            dy = dy * dy
            dx = dx * dx
            dz = dz * dz

        d = torch.mean(dx) + torch.mean(dy) + torch.mean(dz)
        grad = d / 3.0

        if self.loss_mult is not None:
            grad *= self.loss_mult
        return grad


class NCC_vxm(torch.nn.Module):
    """
    Local (over window) normalized cross correlation loss.
    """

    def __init__(self, win=None):
        super(NCC_vxm, self).__init__()
        self.win = win

    def forward(self, y_true, y_pred):

        Ii = y_true
        Ji = y_pred

        # get dimension of volume
        # assumes Ii, Ji are sized [batch_size, *vol_shape, nb_feats]
        ndims = len(list(Ii.size())) - 2
        assert ndims in [1, 2, 3], "volumes should be 1 to 3 dimensions. found: %d" % ndims

        # set window size
        win = [9] * ndims if self.win is None else self.win

        # compute filters
        sum_filt = torch.ones([1, 1, *win]).to("cuda")

        pad_no = math.floor(win[0] / 2)

        if ndims == 1:
            stride = (1)
            padding = (pad_no)
        elif ndims == 2:
            stride = (1, 1)
            padding = (pad_no, pad_no)
        else:
            stride = (1, 1, 1)
            padding = (pad_no, pad_no, pad_no)

        # get convolution function
        conv_fn = getattr(F, 'conv%dd' % ndims)

        # compute CC squares
        I2 = Ii * Ii
        J2 = Ji * Ji
        IJ = Ii * Ji

        I_sum = conv_fn(Ii, sum_filt, stride=stride, padding=padding)
        J_sum = conv_fn(Ji, sum_filt, stride=stride, padding=padding)
        I2_sum = conv_fn(I2, sum_filt, stride=stride, padding=padding)
        J2_sum = conv_fn(J2, sum_filt, stride=stride, padding=padding)
        IJ_sum = conv_fn(IJ, sum_filt, stride=stride, padding=padding)

        win_size = np.prod(win)
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        cc = cross * cross / (I_var * J_var + 1e-5)

        return -torch.mean(cc)

class FastDifferentiableMutualInformationLoss(torch.nn.Module):
    def __init__(self, num_bins=64, sigma=0.5, eps=1e-7, downsample=True):
        super(FastDifferentiableMutualInformationLoss, self).__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.eps = eps
        self.downsample = downsample

    def forward(self, y_true, y_pred):
        # Optional downsampling
        if self.downsample:
            target_size = (32, 32, 32)  # 3D target size
            y_true = F.interpolate(y_true, size=target_size, mode="trilinear", align_corners=False)
            y_pred = F.interpolate(y_pred, size=target_size, mode="trilinear", align_corners=False)

        # Rescale inputs to [0, num_bins - 1]
        y_true = (y_true - y_true.min()) / (y_true.max() - y_true.min() + self.eps) * (self.num_bins - 1)
        y_pred = (y_pred - y_pred.min()) / (y_pred.max() - y_pred.min() + self.eps) * (self.num_bins - 1)

        # Flatten inputs
        y_true = y_true.view(-1)
        y_pred = y_pred.view(-1)

        # Compute soft binning
        y_true_soft = self._soft_binning(y_true)
        y_pred_soft = self._soft_binning(y_pred)

        # Compute joint histogram
        joint_hist = torch.einsum("bi,bj->ij", y_true_soft, y_pred_soft)
        joint_hist = joint_hist / joint_hist.sum()  # Normalize

        # Marginal probabilities
        p_y_true = joint_hist.sum(dim=1, keepdim=True)
        p_y_pred = joint_hist.sum(dim=0, keepdim=True)

        # Compute mutual information
        mi = torch.sum(
            joint_hist * torch.log(joint_hist / (p_y_true @ p_y_pred + self.eps) + self.eps)
        )

        return -mi  # Minimize negative mutual information

    def _soft_binning(self, x):
        bins = torch.linspace(0, self.num_bins - 1, self.num_bins, device=x.device)
        x = x.unsqueeze(-1)  # Add bin dimension
        bin_diffs = (x - bins) ** 2
        soft_bins = torch.exp(-bin_diffs / (2 * self.sigma**2))
        soft_bins = soft_bins / (soft_bins.sum(dim=-1, keepdim=True) + self.eps)
        return soft_bins.clone()  # Ensure it's not modifying in-place

    
class SSIMLoss(torch.nn.Module):
    def __init__(self, win_size=11, reduction="mean"):
        super(SSIMLoss, self).__init__()
        self.win_size = win_size
        self.reduction = reduction
        self.channel = 1  # Assumes single-channel images

        # Create a uniform filter for SSIM computation
        self.weight = torch.ones(1, 1, win_size, win_size, win_size).float()
        self.weight /= self.weight.sum()

    def forward(self, y_true, y_pred):
        # Ensure the weight tensor is on the same device as the input tensors
        weight = self.weight.to(y_true.device)

        # Calculate mean
        mu_y_true = F.conv3d(y_true, weight, padding=self.win_size // 2, groups=self.channel)
        mu_y_pred = F.conv3d(y_pred, weight, padding=self.win_size // 2, groups=self.channel)

        # Calculate variance
        sigma_y_true = F.conv3d(y_true ** 2, weight, padding=self.win_size // 2, groups=self.channel) - mu_y_true ** 2
        sigma_y_pred = F.conv3d(y_pred ** 2, weight, padding=self.win_size // 2, groups=self.channel) - mu_y_pred ** 2

        # Calculate covariance
        sigma_y_true_pred = F.conv3d(y_true * y_pred, weight, padding=self.win_size // 2, groups=self.channel) - mu_y_true * mu_y_pred

        # SSIM formula
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        ssim = ((2 * mu_y_true * mu_y_pred + C1) * (2 * sigma_y_true_pred + C2)) / (
            (mu_y_true ** 2 + mu_y_pred ** 2 + C1) * (sigma_y_true + sigma_y_pred + C2)
        )

        # Convert SSIM to loss (higher SSIM is better, so minimize 1 - SSIM)
        if self.reduction == "mean":
            return 1 - ssim.mean()
        elif self.reduction == "sum":
            return 1 - ssim.sum()
        else:
            return 1 - ssim

class GradientInverseConsistencyLoss(torch.nn.Module):
    def __init__(self, eps=1e-7):
        super(GradientInverseConsistencyLoss, self).__init__()
        self.eps = eps

    def forward(self, phi, phi_inv):
        """
        Args:
            phi: Forward deformation field, shape [B, 3, D, H, W]
            phi_inv: Inverse deformation field, shape [B, 3, D, H, W]

        Returns:
            grad_ic_loss: Gradient Inverse Consistency Loss
        """

        # Compute gradients
        grad_phi = self.compute_gradient(phi)
        grad_phi_inv = self.compute_gradient(phi_inv)

        # Reshape gradients for matrix multiplication
        B, _, _, D, H, W = grad_phi.shape
        grad_phi = grad_phi.permute(0, 3, 4, 5, 1, 2).reshape(B * D * H * W, 3, 3)
        grad_phi_inv = grad_phi_inv.permute(0, 3, 4, 5, 1, 2).reshape(B * D * H * W, 3, 3)

        # Compute Jacobian product
        jacobian_product = torch.matmul(grad_phi, grad_phi_inv)

        # Reshape back to original dimensions
        jacobian_product = jacobian_product.view(B, D, H, W, 3, 3).permute(0, 4, 5, 1, 2, 3)

        # Identity matrix
        identity = torch.eye(3, device=phi.device).view(1, 3, 3, 1, 1, 1)

        # Compute inverse consistency term
        grad_ic_loss = torch.mean((jacobian_product - identity) ** 2)

        return grad_ic_loss

    def compute_gradient(self, field):
        """Compute gradients of the deformation field."""
        dx = field[:, :, 1:, :, :] - field[:, :, :-1, :, :]
        dy = field[:, :, :, 1:, :] - field[:, :, :, :-1, :]
        dz = field[:, :, :, :, 1:] - field[:, :, :, :, :-1]

        # Pad to maintain dimensions
        dx = F.pad(dx, (0, 0, 0, 0, 1, 0))
        dy = F.pad(dy, (0, 0, 1, 0, 0, 0))
        dz = F.pad(dz, (1, 0, 0, 0, 0, 0))

        return torch.stack([dx, dy, dz], dim=2)  # [B, 3, 3, D, H, W]
    
    def compute_gradient_icon_loss(self, phi_AB, phi_BA,img_size):
        D, H, W = img_size
        z, y, x = torch.meshgrid(
            torch.arange(D),
            torch.arange(H),
            torch.arange(W),
            indexing="ij",
        )
        identity_map = torch.stack((x, y, z), dim=0).unsqueeze(0)
        Iepsilon = (
            identity_map
            + torch.randn(*identity_map.shape).to(identity_map.device)
            * 1
            / identity_map.shape[-1]
        )

        # compute squared Frobenius of Jacobian of icon error

        direction_losses = []

        approximate_Iepsilon = phi_AB(phi_BA(Iepsilon))

        inverse_consistency_error = Iepsilon - approximate_Iepsilon

        delta = 0.001

        if len(self.identity_map.shape) == 4:
            dx = torch.Tensor([[[[delta]], [[0.0]]]]).to(self.identity_map.device)
            dy = torch.Tensor([[[[0.0]], [[delta]]]]).to(self.identity_map.device)
            direction_vectors = (dx, dy)

        elif len(self.identity_map.shape) == 5:
            dx = torch.Tensor([[[[[delta]]], [[[0.0]]], [[[0.0]]]]]).to(
                self.identity_map.device
            )
            dy = torch.Tensor([[[[[0.0]]], [[[delta]]], [[[0.0]]]]]).to(
                self.identity_map.device
            )
            dz = torch.Tensor([[[[0.0]]], [[[0.0]]], [[[delta]]]]).to(
                self.identity_map.device
            )
            direction_vectors = (dx, dy, dz)
        elif len(self.identity_map.shape) == 3:
            dx = torch.Tensor([[[delta]]]).to(self.identity_map.device)
            direction_vectors = (dx,)

        for d in direction_vectors:
            approximate_Iepsilon_d = phi_AB(phi_BA(Iepsilon + d))
            inverse_consistency_error_d = Iepsilon + d - approximate_Iepsilon_d
            grad_d_icon_error = (
                inverse_consistency_error - inverse_consistency_error_d
            ) / delta
            direction_losses.append(torch.mean(grad_d_icon_error**2))

        inverse_consistency_loss = sum(direction_losses)

        return inverse_consistency_loss



def PatchwiseRegularization(warped_moving_orig, warped_moving_patched, mask, deformation_field):
    """
    Penalizes differences outside removed patches and adds smoothness to the deformation field.
    """
    # Penalize differences outside patches
    diff = (warped_moving_orig - warped_moving_patched) ** 2
    patch_loss = (diff * mask).mean()

    # # Smoothness regularization on the deformation field
    # dx = deformation_field[:, :, 1:, :, :] - deformation_field[:, :, :-1, :, :]
    # dy = deformation_field[:, :, :, 1:, :] - deformation_field[:, :, :, :-1, :]
    # dz = deformation_field[:, :, :, :, 1:] - deformation_field[:, :, :, :, :-1]
    # smoothness_loss = (dx ** 2).mean() + (dy ** 2).mean() + (dz ** 2).mean()

    return patch_loss

class RegionwiseDSCLoss(torch.nn.Module):
    """
    Region-wise Dice Similarity Coefficient (DSC) Loss.

    Penalizes regions where the alignment worsens compared to the baseline DSC scores.

    Args:
        margin (float): Optional margin to allow small deviations before penalizing.
    """

    def __init__(self, margin=0.01):
        super(RegionwiseDSCLoss, self).__init__()
        self.margin = margin

    def forward(self, def_out, y_seg, x_seg, regions):
        """
        Compute the region-wise DSC penalty loss.

        Args:
            def_out (torch.Tensor): Deformed moving segmentation mask [B, H, W, D].
            y_seg (torch.Tensor): Fixed segmentation mask [B, H, W, D].
            x_seg (torch.Tensor): Moving segmentation mask [B, H, W, D].
            regions (list): List of region IDs.

        Returns:
            torch.Tensor: Region-wise DSC penalty loss (scalar).
        """
        # Compute Dice scores per region
        baseline_dsc = self.compute_dice_per_region(x_seg, y_seg, regions)
        aligned_dsc = self.compute_dice_per_region(def_out, y_seg, regions)

        # Compute region-wise penalties
        penalties = torch.clamp(baseline_dsc - aligned_dsc + self.margin, min=0)
        # Return the mean penalty across regions and batches
        return penalties.mean()

    @staticmethod
    def compute_dice_per_region(pred, target, regions):
        """
        Compute Dice score per region.

        Args:
            pred (torch.Tensor): Predicted segmentation mask [B, H, W, D].
            target (torch.Tensor): Ground truth segmentation mask [B, H, W, D].
            regions (list): List of region IDs.

        Returns:
            torch.Tensor: Dice scores for each region [B, R].
        """
        dice_scores = []
        for region in regions:
            pred_region = (pred == region).float()
            target_region = (target == region).float()

            intersection = (pred_region * target_region).sum(dim=[1, 2, 3])
            union = pred_region.sum(dim=[1, 2, 3]) + target_region.sum(dim=[1, 2, 3])

            dice_score = (2.0 * intersection) / (union + 1e-7)
            dice_scores.append(dice_score)

        return torch.stack(dice_scores, dim=1)  # [B, R]

    
class NCELoss(torch.nn.Module):
    def __init__(self, temperature=0.1):
        super(NCELoss, self).__init__()
        self.temperature = temperature

    def forward(self, query, keys, positives_mask):
        """
        Args:
            query: Query embeddings [B, D]
            keys: Key embeddings [B + N, D] (includes both positive and negative samples)
            positives_mask: Mask to identify positive pairs [B, B + N]
        Returns:
            loss: Scalar NCELoss value
        """
        # Compute similarity logits (scaled dot product)
        logits = torch.mm(query, keys.T) / self.temperature  # [B, B + N]
        # print(f"Logits - min: {logits.min()}, max: {logits.max()}, mean: {logits.mean()}, std: {logits.std()}")

        # Subtract max logits for numerical stability
        logits = logits - torch.max(logits, dim=1, keepdim=True)[0]  # [B, B + N]

        # Compute log probabilities
        exp_logits = torch.exp(logits)
        sum_exp_logits = exp_logits.sum(dim=1, keepdim=True)  # Sum over all (positive + negative)
        log_probs = logits - torch.log(sum_exp_logits + 1e-7)  # Log-softmax [B, B + N]

        # Mask for positive samples and compute loss
        positive_log_probs = log_probs * positives_mask  # Retain only positive log-probs
        positive_loss = -positive_log_probs.sum(dim=1)  # Sum positive log-probs for each query
        return positive_loss.mean()
