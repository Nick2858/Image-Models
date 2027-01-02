import torch
import torch
from torch import nn
from torchinfo import summary
from train_denoise import train
from torchvision import transforms
from torch import optim
from preprocessing import preprocess, cropper, decropper, grid, load_data, postprocess
from denoise import UNetDenoise
import cv2
from train_denoise import noisify
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

path = r"WIN_20270101_04_50_25_Pro.jpg" # #"images/0/DSC09524.jpg""images\0\DSC09791.jpg""DSC02894.jpg""DSC07130.jpg"
original = Image.open(path)
#img = np.array(original.resize((889, 500), Image.Resampling.LANCZOS).convert("RGB"))
img = np.array(original)
chw = np.transpose(img, (2, 0, 1))
print(chw.shape)
crops = cropper(chw, 224, 224, keep_shape=True)


print("loading model")

model = UNetDenoise().to(device)
state_dict = torch.load("model_weights.pth", weights_only=True)
model.load_state_dict(state_dict)
model.eval()
# x = preprocess(img).to(device)


output_crops = []
print("calculating denoise")
with torch.no_grad():
    for im_list in crops:
        crop_row = []
        for crop in im_list:
            x = preprocess(np.transpose(crop, (1, 2, 0))).to(device)
            pred = model(x)
            pred = torch.clamp(pred, 0., 1.)
            img2 = postprocess(pred=pred, img=img)
            crop_row.append(img2)

        output_crops.append(crop_row)

output_img = decropper(output_crops, img.shape[0], img.shape[1])
print(output_img.shape)
denoised = Image.fromarray(output_img)


plt.figure("Original Image")
plt.imshow(original)
plt.title("Original")
plt.axis("off")  

plt.figure("D1 Image")
plt.imshow(denoised)
plt.title("D1")
plt.axis("off")  

plt.show()
