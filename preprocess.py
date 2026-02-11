import os
import nibabel as nib
import numpy as np

def preprocess_ct(ct_image, clip_min=-180, clip_max=400):
    """Preprocess a CT image by clipping to a specified HU range."""
    return np.clip(ct_image, clip_min, clip_max)

def preprocess_mr(mr_image, percentile_range=(0, 95)):
    """Preprocess an MR image by clipping to a percentile intensity range."""
    lower_bound = np.percentile(mr_image, percentile_range[0])
    upper_bound = np.percentile(mr_image, percentile_range[1])
    return np.clip(mr_image, lower_bound, upper_bound)

def preprocess_image(input_path, output_path, modality, clip_min=-180, clip_max=400, percentile_range=(0, 95)):
    """Preprocess a single image based on its modality (CT or MR) and save the result."""
    img = nib.load(input_path)
    img_data = img.get_fdata()
    
    # Preprocess based on modality
    if modality == 'CT':
        processed_data = preprocess_ct(img_data, clip_min, clip_max)
    elif modality == 'MR':
        processed_data = preprocess_mr(img_data, percentile_range)
    else:
        raise ValueError(f"Unsupported modality: {modality}")
    
    # Save the preprocessed image
    processed_img = nib.Nifti1Image(processed_data, img.affine, img.header)
    nib.save(processed_img, output_path)

def preprocess_folder(input_dir, output_dir):
    """
    Preprocess all MRI and CT images in a folder structure like AbdomenMRCT.
    
    Args:
        input_dir (str): Input folder containing imagesTr or imagesTs.
        output_dir (str): Output folder for preprocessed images.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith('.nii.gz'):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            
            # Determine modality from the filename
            if filename.endswith('_0000.nii.gz'):
                modality = 'MR'
            elif filename.endswith('_0001.nii.gz'):
                modality = 'CT'
            else:
                print(f"Skipping unsupported file: {filename}")
                continue
            
            # Preprocess and save
            preprocess_image(input_path, output_path, modality)
            print(f"Processed {filename} as {modality}")

# Example usage
train_input_dir = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\imagesTr\\'
test_input_dir = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\imagesTs\\'
train_output_dir = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\preprocessed_imagesTr\\'
test_output_dir = 'C:\\Users\\lukes\\Desktop\\IR Foundation\\AbdomenMRCT\\preprocessed_imagesTs\\'

# Preprocess training and testing data
preprocess_folder(train_input_dir, train_output_dir)
preprocess_folder(test_input_dir, test_output_dir)
