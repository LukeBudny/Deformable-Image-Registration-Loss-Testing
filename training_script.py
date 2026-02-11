import os
import subprocess

# Define configurations for remove_patches
configs = [
    # {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1,"regularizer_loss_weight":.6,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":.6,"penalty_loss_weight":0,"contrastive_loss_weight":0,"grad_ic_weight":0},
    # {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1.1,"regularizer_loss_weight":.6,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":.5,"penalty_loss_weight":0,"contrastive_loss_weight":0,"grad_ic_weight":0},
    # {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1,"regularizer_loss_weight":.6,"mi_loss_weight":0.1,"ssim_loss_weight":0,"patchwise_weight":.5,"penalty_loss_weight":0,"contrastive_loss_weight":0,"grad_ic_weight":0},
    {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1.1,"regularizer_loss_weight":.6,"patchwise_weight":.5,"patch_size_range":(8,16),"num_patches_range":(5,10)},
    {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1.1,"regularizer_loss_weight":.6,"patchwise_weight":.5,"patch_size_range":(8,16),"num_patches_range":(1,3)},
    {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1.1,"regularizer_loss_weight":.6,"patchwise_weight":.5,"patch_size_range":(4,8),"num_patches_range":(3,5)},
    {"dataset":'LPBA',"max_epoch":20,"ncc_loss_weight":1.1,"regularizer_loss_weight":.6,"patchwise_weight":.5,"patch_size_range":(12,24),"num_patches_range":(3,5)},
    # {"dataset":'LPBA',"ncc_loss_weight":1,"regularizer_loss_weight":.7,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":.5,"penalty_loss_weight":0,"contrastive_loss_weight":0,"grad_ic_weight":0},
    # {"dataset":'LPBA',"ncc_loss_weight":1,"regularizer_loss_weight":.8,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":.6,"penalty_loss_weight":0,"contrastive_loss_weight":0,"grad_ic_weight":0},
    # {"dataset":'LPBA',"ncc_loss_weight":1,"regularizer_loss_weight":.8,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":0,"penalty_loss_weight":0,"contrastive_loss_weight":1,"grad_ic_weight":0},
    # {"dataset":'LPBA',"ncc_loss_weight":1,"regularizer_loss_weight":1,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":0,"penalty_loss_weight":0,"contrastive_loss_weight":1.2,"grad_ic_weight":0},
    # {"dataset":'LPBA',"ncc_loss_weight":1,"regularizer_loss_weight":1,"mi_loss_weight":0,"ssim_loss_weight":0,"patchwise_weight":0,"penalty_loss_weight":1,"contrastive_loss_weight":0,"grad_ic_weight":0},
]


# Path to train.py script
train_script_path = "train.py"

# Function to convert config to command-line arguments
def config_to_args(config):
    args = []
    for key, value in config.items():
        if isinstance(value, tuple):
            args.append(f"--{key}={value[0]},{value[1]}")  # Pass tuples as comma-separated values
        else:
            args.append(f"--{key}={int(value) if isinstance(value, bool) else value}")
    return args

# Run train.py for each configuration
for i, config in enumerate(configs):
    config_name = f"config_{i+1}"

    # Convert configuration to command-line arguments
    args = config_to_args(config)

    # Command to run train.py with the current configuration
    command = ["python", train_script_path] + args

    # Run the script
    print(f"Running configuration {config_name} with args: {args}")
    subprocess.run(command)

    print(f"Configuration {config_name} complete.")
