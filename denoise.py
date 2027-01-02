import torch
from torch import nn
from torchinfo import summary
from train_denoise import train
from torchvision import transforms
from torch import optim
from preprocessing import preprocess, cropper, grid, load_data
import matplotlib.pyplot as plt
import numpy as np
from kornia.filters import spatial_gradient

seed = 42
torch.manual_seed(seed)
generator = np.random.default_rng(seed)
device = "cuda:0" if torch.cuda.is_available() else "cpu"


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False, padding_mode="reflect")
        
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False,padding_mode="reflect")
        
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.relu(self.conv1(x))
        return self.relu(self.conv2(hidden))


class UNetDenoise(nn.Module):
    def __init__(self, base_ch = 32, img_ch = 3):
        super().__init__()
        self.encode1 = ConvBlock(img_ch, base_ch)
        self.encode2 = ConvBlock(base_ch, base_ch*2)
        self.encode3 = ConvBlock(base_ch*2, base_ch*4)
        self.bottleneck = ConvBlock(base_ch*4, base_ch*8)

        self.decode3 = ConvBlock(base_ch*8 + base_ch*4, base_ch*4)
        self.decode2 = ConvBlock(base_ch*4 + base_ch*2, base_ch*2)
        self.decode1 = ConvBlock(base_ch*2 + base_ch, base_ch)
        self.output = nn.Conv2d(base_ch, img_ch, kernel_size=1)

        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encode1(x)                   
        e2 = self.encode2(self.maxpool(e1))    
        e3 = self.encode3(self.maxpool(e2))    
        latent = self.bottleneck(self.maxpool(e3))  

        d3 = self.decode3(torch.cat([self.upsample(latent), e3], dim=1))     
        d2 = self.decode2(torch.cat([self.upsample(d3), e2], dim=1))      
        d1 = self.decode1(torch.cat([self.upsample(d2), e1], dim=1))      

        predicted_noise = self.output(d1)
        return x - predicted_noise

class SpatialLoss(nn.L1Loss):
    def __init__(self, L1_weight=1.0, spatial_weight=0.1,reduction='mean'):
        super().__init__(reduction=reduction)
        self.weight = L1_weight
        self.spatial_weight = spatial_weight

    def forward(self, input, target):
        base_loss = super().forward(input, target)
        
        g_pred = spatial_gradient(input, mode="sobel", normalized=True)
        g_tgt = spatial_gradient(target, mode="sobel", normalized=True)
        spatial_loss = super().forward(g_pred, g_tgt)
        
        return self.weight * base_loss + self.spatial_weight * spatial_loss

if __name__ == "__main__":
    model = UNetDenoise(32, 3).to(device)
    loss_fn = SpatialLoss(spatial_weight=0.1)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(device)

    lr = 1e-3
    min_lr = 1e-6
    eps = 1e-8
    batch_size = 32
    epochs = 2
    num_imgs = 25

    transform = transforms.Compose([
        transforms.ToTensor()

    ])
    
    img_dir = r'images'
    train_size = 0.9
    
    train_dl, test_dl = load_data(img_dir,train_size=train_size, transform=transform, seed=42, num_imgs=num_imgs, std_dev=0)
    
    summary(model, input_size=(1, 3, 224, 224))
    
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=eps)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=min_lr)
    
    hist = train(model=model,dataloaders=(train_dl, test_dl), loss_fn=loss_fn, optimizer=optimizer,scheduler=scheduler, epochs=epochs, device=device, rgb_std_dev_range=(0.02,0.06), grain_std_dev_range=(0.0,0.0), print_freq=30, generator=generator)
    
    torch.save(model.state_dict(), 'model_weights.pth')
    epochs_axis = range(len(hist[0]))

    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs_axis, hist[0], marker="o", linewidth=2, label="Train Loss")
    plt.plot(epochs_axis, hist[1], marker="s", linewidth=2, label="Test Loss")
    plt.title("Autoencoder Training vs. Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(epochs_axis)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    plt.show()
    
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs_axis, hist[2], marker="s", linewidth=2, label="PSNR")
    plt.title("PSNR")
    plt.xlabel("Epoch")
    plt.ylabel("PSNR")
    plt.xticks(epochs_axis)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("PSNR.png", dpi=150)
    plt.show()
