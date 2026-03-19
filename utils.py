import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms


def load_CIFAR10(dataroot='./data'):
    train_transform = transforms.Compose([transforms.ToTensor()])
    val_transform = train_transform

    train_dataset = torchvision.datasets.CIFAR10(
        root=dataroot,
        train=True,
        download=True,
        transform=train_transform
        )

    val_dataset = torchvision.datasets.CIFAR10(
        root=dataroot,
        train=False,
        download=True,
        transform=val_transform
        )

    return torch.stack([tensor for tensor, label in train_dataset + val_dataset])


def load_CIFAR100(dataroot='./data'):
    train_transform = transforms.Compose([transforms.ToTensor()])
    val_transform = train_transform

    train_dataset = torchvision.datasets.CIFAR100(
        root=dataroot,
        train=True,
        download=True,
        transform=train_transform
        )

    val_dataset = torchvision.datasets.CIFAR100(
        root=dataroot,
        train=False,
        download=True,
        transform=val_transform
        )

    return torch.stack([tensor for tensor, label in train_dataset + val_dataset])


def show_comparision(true_images, models, binary_codes, pairs=5, cmap='viridis',
                     save_path="/content/drive/MyDrive/projects/decoder/results.png"):
    binary_codes = binary_codes.to(torch.device('cuda'))

    fig, axs = plt.subplots(pairs, len(models) + 1, figsize=((len(models) + 1) * 2, pairs * 2))
    subplots = []
    if (pairs == 1):
        for j in range(0, len(models) + 1):
            subplots.append(axs[j])
    else:
        for i in range(0, pairs):
            for j in range(0, len(models) + 1):
                subplots.append(axs[i, j])

    for image, n in zip(true_images, range(0, pairs * (len(models) + 1), len(models) + 1)):
        ax = subplots[n]
        image = np.reshape(image, (3, 32, 32))
        image = np.swapaxes(image, 0, 2)
        image = np.swapaxes(image, 0, 1)
        ax.imshow(image)
        # if(n==0):
        # ax.set(title="True image ")

    for i, model in enumerate(models, start=1):
        for binary_code, n in zip(binary_codes, range(i, pairs * (len(models) + 1), len(models) + 1)):
            ax = subplots[n]
            model.eval()
            binary_code = torch.unsqueeze(binary_code, 0)
            image = model(binary_code, torch.device('cuda'))
            image = image.cpu().detach().numpy()
            image = np.reshape(image, (3, 32, 32))
            image = np.swapaxes(image, 0, 2)
            image = np.swapaxes(image, 0, 1)
            ax.imshow(image)
            # if(n==i):
            # ax.set(title=str(i*100) + " epochs")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def show_results(true_images, predicted_images, pairs=3):
    predicted_images = predicted_images.cpu().detach().numpy()

    fig, axs = plt.subplots(pairs, 2, figsize=(4, pairs * 2))
    subplots = []
    if (pairs == 1):
        for j in range(0, 2):
            subplots.append(axs[j])
    else:
        for i in range(0, pairs):
            for j in range(0, 2):
                subplots.append(axs[i, j])

    for image, n in zip(true_images, range(0, pairs * 2, 2)):
        ax = subplots[n]
        image = np.swapaxes(image, 0, 2)
        image = np.swapaxes(image, 0, 1)
        ax.imshow(image)
        ax.set(title="True image " + str(int(n / 2 + 1)))

    for image, n in zip(predicted_images, range(1, pairs * 2, 2)):
        ax = subplots[n]
        image = np.swapaxes(image, 0, 2)
        image = np.swapaxes(image, 0, 1)
        ax.imshow(image)
        ax.set(title="Predicted image " + str(int(n / 2 + 1)))

    plt.tight_layout()
    plt.show()


def show_image(image):
    image = np.swapaxes(image, 0, 2)
    image = np.swapaxes(image, 0, 1)
    plt.imshow(image)