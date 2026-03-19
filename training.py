import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader


def checkpoint(model, optimizer, device, average_loss, epochs, batch_size, checkpoint_url="/content/drive/MyDrive/projects/decoder/checkpoint.pth"):
    checkpoint = {"model" : model,
                  "state_dict" : model.state_dict(),
                  "optimizer_state" : optimizer.state_dict(),
                  "device" : device,
                  "average_loss" : average_loss,
                  "epochs" : epochs,
                  "batch_size" : batch_size}
    torch.save(checkpoint, checkpoint_url)


def load_checkpoint(filepath="/content/drive/MyDrive/projects/decoder/checkpoint.pth"):
    checkpoint = torch.load(filepath)
    model = checkpoint["model"]
    model.optimizer_state = checkpoint["optimizer_state"]
    model.load_state_dict(checkpoint["state_dict"])
    model.device = checkpoint["device"]
    average_loss = checkpoint["average_loss"]
    epochs = checkpoint["epochs"]

    return model, average_loss, epochs


def train_VAE(model,
              dataset,
              codes_rep,
              epochs=20,
              batch_size=100,
              log_interval='default',
              verbose=0):
    if (log_interval == 'default'):
        log_interval = int(len(dataset) / batch_size)

    if (torch.cuda.is_available()):
        device = torch.device('cuda')
        print("Training started on GPU...")
    else:
        device = torch.device('cpu')
        print("Training started on CPU...")

    average_loss = []
    average_loss_enc = []
    data_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss(reduction='sum')

    for epoch in range(1, epochs + 1):
        running_loss = 0
        running_loss_enc = 0
        model.selected_indices = []

        start = time.time()
        for step, image in enumerate(data_loader, start=1):
            image = image.to(device)
            recon_image, loss_enc, _ = model(image, codes_rep, device)
            loss = criterion(recon_image, image) / batch_size
            loss_sum = loss + 10 * loss_enc * (epoch > 2)
            optimizer.zero_grad()
            loss_sum.backward()
            optimizer.step()
            running_loss_enc += loss_enc.item()
            running_loss += loss.item()

            if (step % log_interval == 0):
                average_loss.append(running_loss / log_interval)
                average_loss_enc.append(running_loss_enc / log_interval)
                end = time.time()
                if (verbose):
                    print("epoch: {:>3}/{:>3}{:>5}".format(epoch, epochs, ""),
                          "loss: {:.4f}{:>5}".format(running_loss / log_interval, ""),
                          "Loss_enc: {:.4f}{:>5}".format(running_loss_enc / log_interval, ""),
                          "time: {:.3f}".format(end - start))
                running_loss = 0
                running_loss_enc = 0
                start = time.time()

    print("Training finished")

    model.selected_indices = []

    data_loader_stable = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    with torch.no_grad():
        for iteration, image in enumerate(data_loader_stable):
            image = image.to(device)
            _ = model(image, codes_rep, device)

    dataset_with_codes = [(binary_code, image) for (binary_code, image) in
                          zip(codes_rep[np.array(model.selected_indices)], dataset)]

    return model, dataset_with_codes


def train_VAE34(model,
                dataset,
                codes_rep,
                epochs=20,
                batch_size=100,
                log_interval='default',
                verbose=0):
    if (log_interval == 'default'):
        log_interval = int(len(dataset) / batch_size)

    if (torch.cuda.is_available()):
        device = torch.device('cuda')
        print("Training started on GPU...")
    else:
        device = torch.device('cpu')
        print("Training started on CPU...")

    average_loss = []
    average_loss_enc = []
    data_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, epochs + 1):
        running_loss = 0
        running_loss_enc = 0
        model.selected_indices = []

        start = time.time()
        for step, image in enumerate(data_loader, start=1):
            image = image.to(device)
            recon_image, kl = model.pretraining_forward(image, device)
            loss = model.gaussian_likelihood(recon_image, model.log_scale, image)
            elbo = (kl - loss).mean()
            optimizer.zero_grad()
            elbo.backward()
            optimizer.step()
            running_loss_enc += kl.mean().item()
            running_loss += elbo.item()

            if (step % log_interval == 0):
                average_loss.append(running_loss / log_interval)
                average_loss_enc.append(running_loss_enc / log_interval)
                end = time.time()
                if (verbose):
                    print("epoch: {:>3}/{:>3}{:>5}".format(epoch, epochs, ""),
                          "loss: {:.4f}{:>5}".format(running_loss / log_interval, ""),
                          "loss_enc: {:.4f}{:>5}".format(running_loss_enc / log_interval, ""),
                          "time: {:.3f}".format(end - start))
                running_loss = 0
                running_loss_enc = 0
                start = time.time()

    print("Training finished")

    model.selected_indices = []

    data_loader_stable = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    with torch.no_grad():
        for iteration, image in enumerate(data_loader_stable):
            image = image.to(device)
            _ = model(image, codes_rep, device)

    dataset_with_codes = [(binary_code, image) for (binary_code, image) in
                          zip(codes_rep[np.array(model.selected_indices)], dataset)]

    return model, dataset_with_codes


def train_decoder(model,
                  dataset,
                  epochs=200,
                  batch_size=100,
                  log_interval='default',
                  checkpoint_url="/content/drive/MyDrive/projects/decoder/checkpoint.pth",
                  verbose=0):
    if (log_interval == 'default'):
        log_interval = int(len(dataset) / batch_size)

    if (torch.cuda.is_available()):
        device = torch.device('cuda')
        print("Training started on GPU...")
    else:
        device = torch.device('cpu')
        print("Training started on CPU...")

    average_loss = []
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    criterion = nn.MSELoss(reduction='sum')

    for epoch in range(1, epochs + 1):
        running_loss = 0

        start = time.time()
        for step, (binary_code, image) in enumerate(train_loader, start=1):
            binary_code = binary_code.to(device)
            image = image.to(device)
            output = model(binary_code, device)
            loss = criterion(output, image) / batch_size
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            if (step % log_interval == 0):
                average_loss.append(running_loss / log_interval)
                end = time.time()
                if (verbose):
                    print("epoch: {:>3}/{:>3}{:>5}".format(epoch, epochs, ""),
                          "loss: {:.4f}{:>5}".format(running_loss / log_interval, ""),
                          "time: {:.3f}".format(end - start))
                running_loss = 0
                start = time.time()
        scheduler.step()
        if (epoch % 100 == 0):
            checkpoint(model, optimizer, device, average_loss, epoch, batch_size, checkpoint_url + str(epoch) + '.pth')

    print("Training finished")

    return model, average_loss