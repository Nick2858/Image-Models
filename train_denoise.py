import torch
import torchvision
import matplotlib.pyplot as plt
from torchvision import transforms
from torch import nn
from torch import optim
import numpy as np
import torch.nn.functional as F
from preprocessing import preprocess,postprocess
import cv2
torch.manual_seed(42)
np.random.seed(42)
import numpy as np
from scipy.ndimage import zoom


def noisify(
    ts: torch.Tensor,
    mean: float = 0.0,
    rgb_std_dev_range=(0.01, 0.12),
    grain_std_dev_range=(0.01, 0.12),
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    rng = rng or np.random.default_rng()
    b, c, h, w = ts.shape
    device = ts.device
    grain_size_h = np.random.randint(1,8)
    grain_size_w = np.random.randint(1,8)

    rgb_size_h = np.random.randint(1,8)
    rgb_size_w = np.random.randint(1,8)

    rgb_sigma = rng.uniform(min(rgb_std_dev_range), max(rgb_std_dev_range), size=(b, 1, 1, 1)).astype(np.float32)
    grain_sigma = rng.uniform(min(grain_std_dev_range), max(grain_std_dev_range), size=(b, 1, 1, 1)).astype(np.float32)

    rgb_generator = rng.normal(mean, 1.0, size=(b, c, int(np.ceil(h/rgb_size_h)), int(np.ceil(w/rgb_size_w)))).astype(np.float32) * rgb_sigma
    rgb_noise = zoom(rgb_generator, zoom=(1,1,rgb_size_h, rgb_size_w), order=1)
    rgb_noise = rgb_noise[:,:,:h,:w]


    grain_generator = rng.normal(mean, 1.0, size=(b, 1, int(np.ceil(h/grain_size_h)), int(np.ceil(w/grain_size_w)))).astype(np.float32) * grain_sigma
    grain_noise = zoom(grain_generator, zoom=(1,1,grain_size_h, grain_size_w), order=1)

    grain_noise = grain_noise[:,:,:h, :w]

    noise = torch.from_numpy(rgb_noise + grain_noise).to(device=device, dtype=ts.dtype)
    
    return torch.clamp(ts + noise, 0.0, 1.0)


def train(dataloaders, model, loss_fn, optimizer, epochs, device, rgb_std_dev_range= (0.01,0.12),grain_std_dev_range= (0.01,0.05), batch_size = 1, print_freq = 10, scheduler = None, generator = None):
    
    train_dataloader, test_dataloader = dataloaders[0], dataloaders[1]

    train_loss_array = []
    test_loss_array = [] 
    test_psnr_array = []
    

    for epoch in range(epochs):
        
        num_train_imgs = 0
        model.train()
        train_loss = 0.0
        test_loss = 0.0

        for i, batch in enumerate(train_dataloader):
            imgs, labels = batch
            shapes = list(imgs.shape)
            num_train_imgs += shapes[0]

            noisy_tensor = (noisify(imgs, rgb_std_dev_range=rgb_std_dev_range, grain_std_dev_range=grain_std_dev_range,rng = generator)).to(device)
                
            imgs = imgs.to(device)
            labels = labels.to(device)
            preds = model(noisy_tensor)

            loss = loss_fn(preds, imgs)

            # 1. Guard against NaN / Inf before touching optimizer state
            if not torch.isfinite(loss):
                print(f"NON-FINITE e{epoch} b{i}: loss={loss.item()}")
                optimizer.zero_grad(set_to_none=True)
                continue

            # 2. Log unusual batches before the weight update
            if loss.item() > 0.5:
                print(
                    f"SPIKE e{epoch} b{i}: loss={loss.item():.4f} "
                    f"imgs=[{imgs.min().item():.3f}, {imgs.max().item():.3f}] "
                    f"preds=[{preds.min().item():.3f}, {preds.max().item():.3f}]"
                )

            optimizer.zero_grad()
            loss.backward()

            # 3. Cap gradient norm right after backward(), right before step()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            train_loss += loss.item() * shapes[0]
            #if i % print_freq == 0:
            print(f"Epoch {epoch} - Batch: {i}/{len(train_dataloader) -1 }, loss: {loss.item()}")


        model.eval()

        
        num_test_imgs = 0
        test_psnr = 0
        with torch.no_grad():
            for batch in test_dataloader:
                imgs, labels = batch
                shapes = list(imgs.shape)
                num_test_imgs += shapes[0]
                
                noisy_tensor = (noisify(imgs, rgb_std_dev_range=rgb_std_dev_range, grain_std_dev_range=grain_std_dev_range,rng = generator)).to(device)
                                
                imgs = imgs.to(device)
                labels = labels.to(device)
                preds = model(noisy_tensor)
                
                loss = loss_fn(preds, imgs)


                mse = torch.mean((preds.clamp(0, 1) - imgs) ** 2)
                psnr = 10 * torch.log10(1.0 / mse.clamp(min=1e-10))
                test_psnr += psnr.sum().item()
                

                test_loss += loss.item() * shapes[0]
        
        print(num_train_imgs, num_test_imgs)
        train_loss /= num_train_imgs
        test_loss /= num_test_imgs
        test_psnr /= num_test_imgs

        train_loss_array.append(train_loss)
        test_loss_array.append(test_loss)
        test_psnr_array.append(test_psnr)

        if scheduler:
            scheduler.step(test_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        
        print(f"Epoch {epoch} COMPLETED ---- train loss: {train_loss}, test loss: {test_loss}, test PSNR: {test_psnr}, lr: {current_lr}")

    return [train_loss_array, test_loss_array, test_psnr_array]



if __name__ == "__main__":

    img = cv2.imread(r"images\DSC09235.jpg")
    # img = cv2.resize(img, (889,500))
    
    
    ts = preprocess(img)
    
    noisy_tensor = (noisify(ts, rgb_std_dev_range=(0.02,0.06), grain_std_dev_range=(0.02,0.06),rng = np.random.default_rng(42)))
                    
                

    noise = postprocess(noisy_tensor, img)
    
    # cv2.imshow("noisy",noise)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    cv2.imwrite("noisedemo.jpg", noise)