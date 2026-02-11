import glob
import os, losses, utils
import sys
import torch
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
from torchvision import transforms
from torch import optim
import torch.nn as nn
import matplotlib.pyplot as plt
from natsort import natsorted
from models_cuda import ModeTv2_model
import random
from datetime import datetime
import argparse
import torch.nn.functional as F

parser = argparse.ArgumentParser(description="Train with remove_patches configurations")
parser.add_argument("--patch_size_range", type=str, default="8,16", help="Patch size range as min,max")
parser.add_argument("--num_patches_range", type=str, default="3,5", help="Number of patches range as min,max")
parser.add_argument("--add_noise", type=int, default=0, help="Add noise to patches (0 for False, 1 for True)")
parser.add_argument("--patchwise_weight", type=float, default=0, help="adjust patchwise regularization weight")
parser.add_argument("--penalty_loss_weight", type=float, default=0, help="adjust penalty loss weight")
parser.add_argument("--contrastive_loss_weight", type=float, default=0, help="adjust contrastive loss weight")
parser.add_argument("--grad_ic_weight", type=float, default=0, help="adjust gradient inverse consistency loss weight")
parser.add_argument("--mi_loss_weight", type=float, default=0, help="adjust mi image similarity loss weight")
parser.add_argument("--ssim_loss_weight", type=float, default=0, help="adjust ssim image similarity loss weight")
parser.add_argument("--ncc_loss_weight", type=float, default=1, help="adjust mcc image similarity loss weight")
parser.add_argument("--regularizer_loss_weight", type=float, default=1, help="adjust regularizer image similarity loss weight")
parser.add_argument("--dataset", type=str, default='LBPA', help="dataset name")
parser.add_argument("--lr", type=float, default=.0001, help="learning rate")
parser.add_argument("--cont_training", type=bool, default=False, help="continue training?")
parser.add_argument("--epoch_start", type=int, default=0, help="epoch start for continue training")
parser.add_argument("--max_epoch", type=int, default=10, help="max epoch")

args = parser.parse_args()

# Parse ranges
patch_size_range = tuple(map(int, args.patch_size_range.split(",")))
num_patches_range = tuple(map(int, args.num_patches_range.split(",")))
add_noise = bool(args.add_noise)
patchwise_weight = float(args.patchwise_weight)
penalty_loss_weight = float(args.penalty_loss_weight)
contrastive_loss_weight = float(args.contrastive_loss_weight)
grad_ic_weight = float(args.grad_ic_weight)
mi_loss_weight = float(args.mi_loss_weight)
ssim_loss_weight = float(args.ssim_loss_weight)
ncc_loss_weight = float(args.ncc_loss_weight)
regularizer_loss_weight = float(args.regularizer_loss_weight)
dataset = str(args.dataset)
lr = float(args.lr)
cont_training = bool(args.cont_training)
epoch_start = int(args.epoch_start)
max_epoch = int(args.max_epoch)


def same_seeds(seed):
    # Python built-in random module
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # Torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark=True

same_seeds(24)
class Logger(object):
    def __init__(self, save_dir):
        self.terminal = sys.stdout
        self.log = open(save_dir+"logfile.log", "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass
GPU_iden = 0
def main():

    if dataset == "abdmrct":
        # imagesTr_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\imagesTr\\'
        imagesTr_path ='C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\preprocessed_imagesTr\\'
        masksTr_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\masksTr\\'
        # imagesTs_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\imagesTs\\'
        imagesTs_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\preprocessed_imagesTs\\'
        masksTs_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\masksTs\\'
    elif dataset == 'LPBA':
        imagesTr_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\LPBA\\Train\\'
        imagesTs_path = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\LPBA\\Val\\'

    head_dim = 6
    num_heads = [8,4,2,1,1]
    channels = 8
    formatted_time = datetime.now().strftime("%m_%d_%H_%M")
    if cont_training:
        save_dir = 'LPBA_12_05_02_48_lr_0.0001_ncc_1.0_mi_0.0_ssim_0.0_reg_1.0_mov_pat_0.5_pen_0.0_con_0.0_grad_ic__/'
    else:
        save_dir = '{}_{}_lr_{}_ncc_{}_mi_{}_ssim_{}_reg_{}_pat_{}_pen_{}_con_{}_gradic_{}_/'.format(dataset,formatted_time,lr,ncc_loss_weight,mi_loss_weight,ssim_loss_weight, regularizer_loss_weight,patchwise_weight,penalty_loss_weight,contrastive_loss_weight,grad_ic_weight)
    # save_dir = 'LPBA_11_30_04_59_ncc_1_reg_1_pat_1.0_patch_size_range_(8, 16)_num_patches_range_(3, 5)_add_noise_False54r/'
    if not os.path.exists('experiments/' + save_dir):
        os.makedirs('experiments/' + save_dir)
    if not os.path.exists('logs/' + save_dir):
        os.makedirs('logs/' + save_dir)
    sys.stdout = Logger('logs/' + save_dir)
    f = open(os.path.join('logs/'+save_dir, 'losses and dice' + ".txt"), "a")

    if dataset == "abdmrct":
        img_size = (192, 160, 192)
    elif dataset == 'LPBA':
        img_size = (160, 192, 160)


    '''
    Initialize model
    '''
    model = ModeTv2_model(img_size, head_dim=head_dim, num_heads=num_heads,channels=channels//2, scale=1)
    model.cuda()

    '''
    Initialize spatial transformation function
    '''
    reg_model = utils.register_model(img_size, 'nearest')
    reg_model.cuda()


    '''
    If continue from previous training
    '''
    if cont_training:
        model_dir = 'experiments/'+save_dir
        updated_lr = round(lr * np.power(1 - (epoch_start) / max_epoch,0.9),8)
        best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[-1])['state_dict']
        model.load_state_dict(best_model)
        print(model_dir + natsorted(os.listdir(model_dir))[-1])
    else:
        updated_lr = lr

    if dataset == 'LPBA':
        pkl_files = [os.path.join(folder, file) for folder in [imagesTr_path, imagesTs_path] for file in os.listdir(folder) if file.endswith('.pkl')]
        all_segmentation_maps = [utils.pkload(file)[1] for file in pkl_files]
    elif dataset == 'abdmrct':
        mask_files = glob.glob(masksTr_path+'*.nii.gz')+glob.glob(masksTs_path+'*.nii.gz')
        all_segmentation_maps = [utils.load_segmentation_map(file) for file in mask_files]  # Replace with loading logic
    global_seg_table = np.unique(np.concatenate([np.unique(map) for map in all_segmentation_maps]))

    '''
    Initialize training
    ''' 
    # Specify your folder paths

    train_composed = transforms.Compose([trans.NumpyType((np.float32, np.float32)),])
    val_composed = transforms.Compose([
        # trans.Seg_norm(global_seg_table),
                                       trans.NumpyType((np.float32, np.int16))])

    if dataset == 'LPBA':
        train_set = datasets.LPBABrainDatasetS2S(glob.glob(imagesTr_path + '*.pkl'), transforms=train_composed)
        val_set = datasets.LPBABrainInferDatasetS2S(glob.glob(imagesTs_path + '*.pkl'), transforms=val_composed)
        train_loader = DataLoader(train_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
        train_size = train_set.__len__()
    elif dataset == 'abdmrct':
        # Generate paired_data and unpaired_data
        paired__tr_data, unpaired_tr_data = utils.generate_paired_and_unpaired_data(imagesTr_path, masksTr_path)
        paired__ts_data, _ = utils.generate_paired_and_unpaired_data(imagesTs_path, masksTs_path)
        train_set = datasets.AbdomenMRCT(paired__tr_data, unpaired_tr_data,transforms=train_composed)
        val_set = datasets.AbdomenMRCTinfer(paired__ts_data, transforms=val_composed)
        train_loader = DataLoader(train_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
        train_size = 40


    optimizer = optim.Adam(model.parameters(), lr=updated_lr, weight_decay=0, amsgrad=True)
    best_dsc = 0
    # torch.autograd.set_detect_anomaly(True)
    for epoch in range(epoch_start, max_epoch):
        print('Training Starts')
        '''
        Training
        '''
        loss_all = utils.AverageMeter()
        idx = 0
        for batch in train_loader:
            for data in batch:
                idx += 1
                model.train()
                adjust_learning_rate(optimizer, epoch, max_epoch, lr)
                data = [t.cuda() for t in data]

                x = data[0]
                y = data[1]
                x_seg = data[2]
                y_seg = data[3]
                if dataset == 'LPBA':
                    y_neg = data[4]
                output = model(x,y)

                loss = 0
                loss_vals = [0.0,0.0,0,0,0,0,0,0]
                if ncc_loss_weight > 0:
                    NCC_vxm = losses.NCC_vxm()
                    loss_vals[0] = NCC_vxm(output[0], y) * ncc_loss_weight
                    loss += loss_vals[0]
                if mi_loss_weight > 0:
                    MutualInformationLoss = losses.FastDifferentiableMutualInformationLoss()
                    loss_vals[1] = MutualInformationLoss(output[0], y) * mi_loss_weight
                    loss += loss_vals[1]
                if ssim_loss_weight > 0:
                    SSIMLoss = losses.SSIMLoss()
                    loss_vals[2] = SSIMLoss(output[0], y) * ssim_loss_weight
                    loss += loss_vals[2]
                if regularizer_loss_weight > 0:
                    Grad3d = losses.Grad3d(penalty='l2')
                    loss_vals[3] = Grad3d(output[1], y) * regularizer_loss_weight
                    loss += loss_vals[3]

                # patchwise regularization
                if patchwise_weight > 0:
                    x_patched, mask = utils.remove_patches(x.clone())
                    # y_patched, mask_y = utils.remove_patches(y.clone())
                    output_patched = model(x_patched, y)
                    loss_vals[4] = losses.PatchwiseRegularization(output[0], output_patched[0], mask,output[1]) * patchwise_weight
                    loss += loss_vals[4]

                #baseline penalty loss
                if penalty_loss_weight > 0:

                    def_out = reg_model([x_seg.cuda().float(), output[1].cuda()])  # Deformed moving mask

                    # Compute the region-wise DSC penalty loss
                    regionwise_dsc_loss_fn = losses.RegionwiseDSCLoss(margin=0.0)
                    loss_vals[5] = regionwise_dsc_loss_fn(def_out, y_seg, x_seg, global_seg_table) * penalty_loss_weight
                    loss += loss_vals[5]

                # Regularization to avoid zero outputs
                if contrastive_loss_weight > 0:
                    # Ensure output[0] has valid values
                    clamped_output  = torch.clamp(output[0], min=1e-6)

                    # Query and key embeddings
                    query_embeddings = F.normalize(F.interpolate(y, scale_factor=0.5, mode='trilinear', align_corners=False).view(1, -1), dim=1)
                    key_embeddings = F.normalize(F.interpolate(clamped_output, scale_factor=0.5, mode='trilinear', align_corners=False).view(1, -1), dim=1)

                    # Negative samples
                    y_neg = y_neg.view(-1, *y_neg.shape[2:])
                    negative_embeddings = F.normalize(F.interpolate(y_neg, scale_factor=0.5, mode='trilinear', align_corners=False).view(y_neg.size(0), -1), dim=1)

                    # print(f"Query embeddings - min: {query_embeddings.min()}, max: {query_embeddings.max()}, mean: {query_embeddings.mean()}, std: {query_embeddings.std()}")
                    # print(f"Key embeddings - min: {key_embeddings.min()}, max: {key_embeddings.max()}, mean: {key_embeddings.mean()}, std: {key_embeddings.std()}")
                    # print(f"Negative embeddings - min: {negative_embeddings.min()}, max: {negative_embeddings.max()}, mean: {negative_embeddings.mean()}, std: {negative_embeddings.std()}")


                    # Combine key and negative embeddings
                    all_embeddings = torch.cat([key_embeddings, negative_embeddings], dim=0)

                    # Create positive mask
                    positives_mask = torch.zeros(1, all_embeddings.size(0), device=query_embeddings.device)
                    positives_mask[:, :1] = torch.eye(1, device=query_embeddings.device)

                    # Compute InfoNCE loss
                    info_nce_loss_fn = losses.NCELoss(temperature=0.07)
                    loss_vals[6] = info_nce_loss_fn(query_embeddings, all_embeddings, positives_mask) * contrastive_loss_weight
                    loss += loss_vals[6]


                #gradient inverse consistency loss
                if grad_ic_weight > 0:
                    back_output = model(y,x)
                    GradIC = losses.GradientInverseConsistencyLoss()
                    loss_vals[7] = GradIC(output[1],back_output[1]) * grad_ic_weight
                    loss += loss_vals[7]


                loss_all.update(loss.item(), y.numel())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                print('Iter {} of {} loss {:.4f}, NCC: {:.6f}, MI: {:.6f}, SSIM: {:.6f}, Reg: {:.6f},Patch Reg: {:.6f},Penalty loss: {:.6f},Contrast loss: {:.6f},GradIC loss: {:.6f}'.format(idx,train_size, loss.item(), loss_vals[0], loss_vals[1],loss_vals[2],loss_vals[3],loss_vals[4],loss_vals[5],loss_vals[6],loss_vals[7]))
        print('{} Epoch {} loss {:.4f}'.format(save_dir, epoch, loss_all.avg))
        print('Epoch {} loss {:.4f}'.format(epoch, loss_all.avg), file=f, end=' ')
        '''
        Validation
        '''
        eval_dsc = utils.AverageMeter()
        with torch.no_grad():
            for data in val_loader:
                model.eval()
                data = [t.cuda() for t in data]
                x = data[0]
                y = data[1]
                x_seg = data[2]
                y_seg = data[3]

                output = model(x,y)
                def_out = reg_model([x_seg.cuda().float(), output[1].cuda()])

                dsc = utils.dice_val_VOI(def_out.long(), y_seg.long(),global_seg_table)
                baseline_dsc = utils.dice_val_VOI(x_seg.long(), y_seg.long(),global_seg_table)
                eval_dsc.update(dsc.item(), x.size(0))
                print(epoch, 'average dsc:',dsc.item(),"baseline dsc: ",baseline_dsc)
                
        best_dsc = max(eval_dsc.avg, best_dsc)
        print("This is the average dsc score: ",eval_dsc.avg)
        print("This is the average dsc score: ",eval_dsc.avg, file=f)
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_dsc': best_dsc,
            'optimizer': optimizer.state_dict(),
        }, save_dir='experiments/' + save_dir, filename='dsc{:.3f}.pth.tar'.format(eval_dsc.avg))
        loss_all.reset()

def comput_fig(img):
    img = img.detach().cpu().numpy()[0, 0, 48:64, :, :]
    fig = plt.figure(figsize=(12, 12), dpi=180)
    for i in range(img.shape[0]):
        plt.subplot(4, 4, i + 1)
        plt.axis('off')
        plt.imshow(img[i, :, :], cmap='gray')
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig

def adjust_learning_rate(optimizer, epoch, MAX_EPOCHES, INIT_LR, power=0.9):
    for param_group in optimizer.param_groups:
        param_group['lr'] = round(INIT_LR * np.power(1 - (epoch) / MAX_EPOCHES, power), 8)

def mk_grid_img(grid_step, line_thickness=1, grid_sz=(160, 192, 160)):
    grid_img = np.zeros(grid_sz)
    for j in range(0, grid_img.shape[1], grid_step):
        grid_img[:, j+line_thickness-1, :] = 1
    for i in range(0, grid_img.shape[2], grid_step):
        grid_img[:, :, i+line_thickness-1] = 1
    grid_img = grid_img[None, None, ...]
    grid_img = torch.from_numpy(grid_img).cuda()
    return grid_img

def save_checkpoint(state, save_dir='models', filename='checkpoint.pth.tar', max_model_num=8):
    torch.save(state, save_dir+filename)
    model_lists = natsorted(glob.glob(save_dir + '*'))
    while len(model_lists) > max_model_num:
        os.remove(model_lists[0])
        model_lists = natsorted(glob.glob(save_dir + '*'))

if __name__ == '__main__':
    '''
    GPU configuration
    '''

    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    torch.cuda.set_device(GPU_iden)
    GPU_avai = torch.cuda.is_available()
    print('Currently using: ' + torch.cuda.get_device_name(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))
    main()
