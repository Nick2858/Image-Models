import torch
import torchvision
import matplotlib.pyplot as plt
from torchvision import transforms
from torch import nn
from torch import optim
import numpy as np
import torch.nn.functional as F
from preprocessing import preprocess
torch.manual_seed(42)
np.random.seed(42)

def noisify(shapes, mean=0, std_dev=0.3):
    return np.random.normal(loc=mean, scale=std_dev, size=shapes)

def train(dataloaders, model, loss_fn, optimizer, epochs, device, batch_size = 1, print_freq = 10):
    
    train_dataloader, test_dataloader = dataloaders[0], dataloaders[1]

    train_loss_array = []
    test_loss_array = [] 

    

    for epoch in range(epochs):
        
        num_train_imgs = 0
        model.train()
        train_loss = 0.0
        test_loss = 0.0

        for i, batch in enumerate(train_dataloader):
            imgs, labels = batch
            shapes = list(imgs.shape)
            num_train_imgs += shapes[0]

            imgs = imgs.to(device)
            labels = labels.to(device)

            noisy_tensor = torch.FloatTensor(noisify(shapes)).to(device)
    
            imgs_noisy = imgs + noisy_tensor

            imgs_noisy = torch.clamp(imgs_noisy, 0., 1.)

            preds = model(imgs_noisy)

            loss = loss_fn(preds, imgs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * shapes[0]
            
            print(f"Epoch {epoch} - Batch: {i}/{len(train_dataloader) -1 }")


        model.eval()

        
        num_test_imgs = 0
        with torch.no_grad():
            for batch in test_dataloader:
                imgs, labels = batch
                shapes = list(imgs.shape)
                num_test_imgs += shapes[0]
                imgs = imgs.to(device)
                labels = labels.to(device)
                noisy_tensor = torch.FloatTensor(noisify(shapes)).to(device)
                    
                imgs_noisy = imgs + noisy_tensor
                imgs_noisy = torch.clamp(imgs_noisy, 0., 1.)

                preds = model(imgs_noisy)

                loss = loss_fn(preds, imgs)

                test_loss += loss.item()

        print(num_train_imgs, num_test_imgs)
        train_loss /= num_train_imgs
        test_loss /= num_test_imgs

        train_loss_array.append(train_loss)
        test_loss_array.append(test_loss)

        print(f"Epoch {epoch} COMPLETED ---- train loss: {train_loss}, test loss: {test_loss}")

    return [train_loss_array, test_loss_array]