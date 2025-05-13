import numpy as np
from skimage.restoration import denoise_tv_bregman
from skimage import morphology as skmorph

def denoise_image(image:np.ndarray)->np.ndarray:
    """ Denoise the input image using TV Bregman denoising method. """
    return denoise_tv_bregman(image, weight=1/0.1)

def stretch_contrast(img:np.ndarray)->np.ndarray:
    """ Stretch the contrast of the image to enhance features. """
    img -= np.min(img)  # normalize to [0, 1]
    img *= (1 / np.max(img))  # scale to [0, 1]
    return img

def normalize(img:np.ndarray)->np.ndarray:
    """
    Apply non-uniform contrast enhancement using Top-Hat transform.
    The Top-Hat transform is used to enhance features in the image.
    """
    # Apply a morphological closing operation to remove background structures
    img -= skmorph.closing(img, skmorph.disk(10))
    img -= np.min(img)  # normalize to [0, 1]
    img *= (1 / max(1e-5, np.max(img)))  # scale to avoid division by zero
    return img

def enhance_image(image: np.ndarray)-> np.ndarray:
    """
    Enhance the image using denoising and contrast enhancement.
    This function first denoises the image, then applies contrast stretching and normalization.
    """
    # Step 2: Contrast stretching to enhance features
    image = stretch_contrast(image)
    
    # Step 3: Normalize the image using Top-Hat transform for better foreground-background distinction
    enhanced_image = normalize(image)
    
    return enhanced_image
