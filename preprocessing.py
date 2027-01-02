import PIL
import cv2
import numpy as np
import math
import os
import torchvision
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class CroppedDataset(Dataset):
    def __init__(self, arrays, label= 0, transform=None):
        self.arrays = arrays
        self.label = label
        
        self.transform = transform
    
    def __len__(self):
        return len(self.arrays)
    
    def __getitem__(self, idx):
        arr = np.array(self.arrays[idx], copy=True)
        img = torch.from_numpy(arr).float()

        if self.transform is not None:
            img = self.transform(img)

        return img, self.label





def grid(img):
    flipx = np.flip(img, axis=2)
    flipy = np.flip(img, axis=1)
    flipxy = np.flip(flipx, axis=1)

    top = np.concatenate((img, flipx), axis = 2)
    bottom = np.concatenate((flipy, flipxy), axis=2)
    grid = np.concatenate((top, bottom), axis=1)
    return grid


def cropper(image, h, w, keep_shape = False):
    c, height, width = image.shape
    h_iter = math.ceil(height/h)
    w_iter = math.ceil(width/w)
    
    img_grid = grid(image)
    
    batch = []
    
    for i in range(h_iter):
        h_batch = []
        for j in range(w_iter):
            x_0 = j * w
            x_1 = (j+1) * w
            y_0 = i * h
            y_1 = (i+1) * h
            crop = img_grid[:, y_0:y_1, x_0:x_1]

            if keep_shape:
                h_batch.append(crop)
            else:
                batch.append(crop)

        if keep_shape:
            batch.append(h_batch)
    
    return batch

def decropper(crops, h, w):
    
    result = 0
    for i, im_list in enumerate(crops):
        row = 0
        last_img = 0
        for j, img in enumerate(im_list):
            if j == 0:
                row = img
            else:
                row = np.concatenate((row, img), axis = 1)
        if i == 0:
            result = row
        else:
            result = np.concatenate((result, row), axis=0)
            print(result.shape)

    return result[:h,:w,:]


def load_data(path, transform=None, train_size=0.9,  seed=42, num_imgs = None, batch_size = 32, h=224, w=224, std_dev = 0):
    np.random.default_rng(seed)
    
    
    #dataset = torchvision.datasets.ImageFolder(path, transform=transforms.ToTensor())
    img_dirs = os.listdir(path)
    if num_imgs == None or num_imgs > len(img_dirs):
        num_imgs = len(img_dirs)
    
    chosen_imgs = np.random.choice(img_dirs, num_imgs, replace=False)
    
    
    
    imgs = []
    
    dataset_array = []
    empty_crops = 0
    good_crops = 0
    for i, img_path in enumerate(chosen_imgs):
        with Image.open(os.path.join(path,img_path)) as pil_img:
            rgb = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        print(f"loading image {i + 1}/{len(chosen_imgs)}")
        for crop in cropper(chw, h, w):
            if np.std(crop) >= std_dev:        
                dataset_array.append(crop)
                good_crops += 1
  
            else:
                empty_crops += 1
                # print(crop.shape)
                # crop_im = np.transpose(crop, (1, 2, 0))
                # print(crop_im.shape)
                # img_rgb = Image.fromarray((crop_im * 255).astype(np.uint8))
                # img_rgb.show()
    print(empty_crops, good_crops)
            

    full_ds = CroppedDataset(dataset_array, 0)

    generator = torch.Generator().manual_seed(seed)
    train_ds, test_ds = torch.utils.data.random_split(full_ds, [train_size, 1- train_size], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1)
    
    return train_loader, test_loader



def preprocess(img):
    h, w, c = img.shape
    grid_np = grid(img=np.transpose(img, (2, 0, 1)) / 255.0)
    new_h = ((h + 7) // 8) * 8
    new_w = ((w + 7) // 8) * 8
    img_np = grid_np[:, 0:new_h, 0:new_w].copy()
    ts = torch.from_numpy(img_np)
    return ts.to(dtype=torch.float32).unsqueeze(0)
    
    return ts.to(dtype=torch.float32).unsqueeze(0)

def postprocess(pred, img):
    h, w, c = img.shape
    np_pred = pred[:, :, 0:h, 0:w].squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return np.round(np.clip(np_pred, 0.0, 1.0) * 255.0).astype(np.uint8)

    
if __name__ == "__main__":
    # img = cv2.imread(r"images\0\c3wallpaper.jpg")
    # batch = cropper(image=img, h= 300, w = 300)
    # print(batch.shape)
    # ds = preprocess('images')
    # print(ds)

    load_data('images')
    