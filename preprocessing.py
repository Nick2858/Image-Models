import PIL
import cv2
import numpy as np
import math
import os
import torchvision
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class CroppedDataset(Dataset):
    def __init__(self, arrays, label= 0, transform=None):
        self.arrays = arrays
        self.label = label
        
        self.transform = transform
    
    def __len__(self):
        return len(self.arrays)
    
    def __getitem__(self, idx):
        arr = np.array(self.arrays[idx], copy=True)
#        img = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

        if self.transform is not None:
            img = self.transform(img)

        return arr, self.label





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

def load_data(path, transform=None, train_size=0.9,  seed=42, batch_size = 32, h=224, w=224):
    dataset = torchvision.datasets.ImageFolder(path, transform=transforms.ToTensor())
    imgs = iter(dataset) 

    dataset_array = []
    for img in imgs:
        crops = cropper(img[0].mul(255).round().numpy(), h, w)
        dataset_array = dataset_array + crops

    full_ds = CroppedDataset(dataset_array, 0)

    train_ds, test_ds = torch.utils.data.random_split(full_ds, [train_size, 1- train_size])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1)
    
    return train_loader, test_loader



def preprocess(img):
    h,w,c = img.shape
    to_tensor = transforms.ToTensor()
    grid_np = grid(img=np.transpose(img, (2,0,1))/255)
    new_h = 8 - (h % 8) + h
    new_w = 8 - (w % 8) + w
    print(new_h,new_w)
    img_np = grid_np[:, 0:new_h, 0:new_w]
    ts = torch.from_numpy(img_np)
    print(torch.max(ts))
    
    return ts.to(dtype=torch.float32).unsqueeze(0)

def postprocess(pred, img):
    h,w,c = img.shape
    return (pred[:,:,0:h, 0:w]).squeeze(0).permute(1, 2, 0).numpy()

    
if __name__ == "__main__":
    # img = cv2.imread(r"images\0\c3wallpaper.jpg")
    # batch = cropper(image=img, h= 300, w = 300)
    # print(batch.shape)
    # ds = preprocess('images')
    # print(ds)

    load_data('images')
    