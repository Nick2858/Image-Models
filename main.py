import torch
import torch
from torch import nn
from torchinfo import summary
from train_denoise import train
from torchvision import transforms
from torch import optim
from preprocessing import preprocess, cropper, grid, load_data, postprocess
from denoise import UNetDenoise
import cv2

path = r"images/0/c3wallpaper.jpg"

img = cv2.imread(path)
print("loading model")
model = UNetDenoise()
state_dict = torch.load("model_weights.pth", weights_only=True)
model.load_state_dict(state_dict)
model.eval()


print("calculating denoise")
with torch.no_grad():
    pred = model(preprocess(img))
img2 = postprocess(pred=pred, img=img)

cv2.imshow("post_proc", img2)
cv2.waitKey(0)
cv2.destroyAllWindows()