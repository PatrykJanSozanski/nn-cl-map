import torch
from torch import nn
import torch.nn.functional as F


class CIFAREncoderArchitecture(nn.Module):

    def __init__(self, latent_space_size=1000, c=64):
        super().__init__()
        self.latent_space_size = latent_space_size
        self.c = c

        # layers:
        # 1st convolution layer: f 3 -> 32, s 32 -> 16
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=int(self.c / 2), kernel_size=3, stride=2, padding=1,
                               bias=False)
        self.conv1_bn = nn.BatchNorm2d(int(self.c / 2))
        # 2nd convolution layer: f 32 -> 64, s 16 -> 8
        self.conv2 = nn.Conv2d(in_channels=int(self.c / 2), out_channels=int(self.c), kernel_size=3, stride=2,
                               padding=1, bias=False)
        self.conv2_bn = nn.BatchNorm2d(int(self.c))
        # 3rd convolution layer: f 64 -> 128, s 8 -> 4
        self.conv3 = nn.Conv2d(in_channels=self.c, out_channels=int(self.c * 2), kernel_size=3, stride=2, padding=1,
                               bias=False)
        self.conv3_bn = nn.BatchNorm2d(self.c * 2)
        # fully connected layer: 2048 -> 1000
        self.dl = nn.Linear(self.c * 2 * 16, self.latent_space_size)

    def forward(self, X, device):
        X = torch.tensor(X).float()

        X = self.conv1(X)
        X = self.conv1_bn(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = self.conv2(X)
        X = self.conv2_bn(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = self.conv3(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = self.conv3_bn(X)
        X = X.view([-1, self.c * 2 * 16])
        encodings = self.dl(X)

        return encodings


class CIFARDecoderArchitecture(nn.Module):

    def __init__(self, latent_space_size=1000, c=64):
        super().__init__()
        self.latent_space_size = latent_space_size
        self.c = c

        # layers:
        # 1st fully connected layer: 1000 -> 1500
        self.dl1 = nn.Linear(in_features=int(self.latent_space_size),
                             out_features=int(self.latent_space_size * 1.5))
        # 2nd fully connected layer: 1500 -> 6144
        self.dl2 = nn.Linear(in_features=int(self.latent_space_size * 1.5),
                             out_features=int(self.c * 3 / 2 * 8 * 8))
        # 1st deconvolution layer: f 96 -> 512, s 8 -> 13
        self.dc1 = nn.ConvTranspose2d(in_channels=int(self.c * 3 / 2),
                                      out_channels=int(self.c * 8),
                                      kernel_size=(3, 3),
                                      stride=(2, 2),
                                      padding=(2, 2),
                                      output_padding=0,
                                      bias=False)
        self.dc1_bn = nn.BatchNorm2d(num_features=int(self.c * 8))
        # 2nd deconvolution layer: f 512 -> 768, s 13 -> 28
        self.dc2 = nn.ConvTranspose2d(in_channels=int(self.c * 8),
                                      out_channels=int(self.c * 12),
                                      kernel_size=(4, 4),
                                      stride=(2, 2),
                                      padding=0,
                                      output_padding=0,
                                      bias=False)
        self.dc2_bn = nn.BatchNorm2d(num_features=int(self.c * 12))
        # 3rd deconvolution layer: f 768 -> 640, s 28 -> 29
        self.dc3 = nn.ConvTranspose2d(in_channels=int(self.c * 12),
                                      out_channels=int(self.c * 10),
                                      kernel_size=(4, 4),
                                      stride=(1, 1),
                                      padding=0,
                                      output_padding=0,
                                      bias=False)
        self.dc3_bn = nn.BatchNorm2d(num_features=int(self.c * 10))
        # 4th deconvolution layer: f 640 -> 3, s 29 -> 32
        self.dc4 = nn.ConvTranspose2d(in_channels=int(self.c * 10),
                                      out_channels=3,
                                      kernel_size=(4, 4),
                                      padding=(1, 1),
                                      output_padding=0,
                                      bias=False)

    def forward(self, X, device):
        X = torch.tensor(X).float()

        X = self.dl1(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = self.dl2(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = X.view(-1, int(self.c * 3 / 2), 8, 8)
        X = self.dc1(X)
        X = self.dc1_bn(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = self.dc2(X)
        X = self.dc2_bn(X)
        X = F.leaky_relu(X, negative_slope=0.05)
        X = self.dc3(X)
        X = self.dc3_bn(X)
        X = self.dc4(X)
        X = torch.sigmoid(X)

        return X


# zachłanny algorytm regularyzacji z BinPlay
class CIFARVAE(nn.Module):

    def __init__(self, latent_space_size=1000, c=64):
        super().__init__()
        self.latent_space_size = latent_space_size
        self.c = c
        self.selected_indices = []
        self.big_number = 99999

        self.encoder = CIFAREncoderArchitecture(latent_space_size, c)
        self.decoder = CIFARDecoderArchitecture(latent_space_size, c)

    def forward(self, X, binary_codes_rep, device):
        binary_codes_rep = binary_codes_rep.to(device)

        batch_size = X.size(0)
        binary_codes_rep = binary_codes_rep.repeat([batch_size, 1, 1])
        embeddings = self.encoder(X, device)
        embeddings_rep = embeddings.repeat([len(binary_codes_rep[0]), 1, 1]).transpose(0, 1)

        min_codes = torch.pow(binary_codes_rep - embeddings_rep, 2).sum(2)
        sum_dist = 0
        min_codes[:, self.selected_indices] = self.big_number
        selected_indices = []

        for i in range(batch_size):
            local_min = min_codes[i].min(0)
            sum_dist += local_min.values
            selected_indices.append(int(local_min.indices))
            min_codes[:, local_min.indices] = self.big_number

        self.selected_indices += selected_indices

        recon_X = self.decoder(embeddings, device)

        return recon_X, sum_dist, selected_indices


# algorytm regularyzacji z hipersferą
class CIFARVAE2(nn.Module):

    def __init__(self, latent_space_size=1000, c=64):
        super().__init__()
        self.latent_space_size = latent_space_size
        self.c = c
        self.selected_indices = []
        self.big_number = 99999

        self.encoder = CIFAREncoderArchitecture(latent_space_size, c)
        self.decoder = CIFARDecoderArchitecture(latent_space_size, c)

    def forward(self, X, binary_codes_rep, device):
        binary_codes_rep = binary_codes_rep.to(device)

        batch_size = X.size(0)
        binary_codes_rep = binary_codes_rep.repeat([batch_size, 1, 1])
        embeddings = self.encoder(X, device)
        embeddings_rep = embeddings.repeat([len(binary_codes_rep[0]), 1, 1]).transpose(0, 1)

        min_codes = torch.pow(binary_codes_rep - embeddings_rep, 2).sum(2)
        sum_dist = 0
        min_codes[:, self.selected_indices] = self.big_number
        selected_indices = []

        for i in range(batch_size):
            local_min = min_codes[i].min(0)
            sum_dist += pow(pow(torch.norm(embeddings_rep[i][int(local_min.indices)]), 2) - self.latent_space_size, 2)
            selected_indices.append(int(local_min.indices))
            min_codes[:, local_min.indices] = self.big_number

        self.selected_indices += selected_indices

        recon_X = self.decoder(embeddings, device)

        return recon_X, sum_dist, selected_indices


# algorytm regularyzacji jak w VAE ze stałymi odchyleniami standardowymi
class CIFARVAE3(nn.Module):

    def __init__(self, latent_space_size=1000, c=64, std_c=0.5):
        super().__init__()
        self.latent_space_size = latent_space_size
        self.c = c
        self.selected_indices = []
        self.big_number = 99999

        self.encoder = CIFAREncoderArchitecture(latent_space_size, c)
        self.decoder = CIFARDecoderArchitecture(latent_space_size, c)

        # distribution parameters
        self.fc_mu = nn.Linear(latent_space_size, latent_space_size)
        # self.fc_var = nn.Linear(latent_space_size, latent_space_size)
        self.std_c = std_c

        # for the gaussian likelihood
        self.log_scale = nn.Parameter(torch.Tensor([0.0]))

    def gaussian_likelihood(self, x_hat, logscale, x):
        scale = torch.exp(logscale)
        mean = x_hat
        dist = torch.distributions.Normal(mean, scale)

        # measure prob of seeing image under p(x|z)
        log_pxz = dist.log_prob(x)
        return log_pxz.sum(dim=(1, 2, 3))

    def kl_divergence(self, z, mu, std):
        # --------------------------
        # Monte carlo KL divergence
        # --------------------------
        # 1. define the first two probabilities (in this case Normal for both)
        p = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(std))
        q = torch.distributions.Normal(mu, std)

        # 2. get the probabilities from the equation
        log_qzx = q.log_prob(z)
        log_pz = p.log_prob(z)

        # kl
        kl = (log_qzx - log_pz)
        kl = kl.sum(-1)
        return kl

    def pretraining_forward(self, X, device):
        # encode x to get the mu and variance parameters
        X_encoded = self.encoder(X, device)
        mu = self.fc_mu(X_encoded).to(device)
        # log_var = self.fc_var(x_encoded)
        log_var = torch.full(mu.shape, self.std_c).to(device)

        # sample z from q
        std = torch.exp(log_var / 2)
        q = torch.distributions.Normal(mu, std)
        z = q.rsample()

        # decoded
        x_hat = self.decoder(z, device)

        # kl
        kl = self.kl_divergence(z, mu, std)

        return x_hat, kl

    def forward(self, X, binary_codes_rep, device):
        binary_codes_rep = binary_codes_rep.to(device)

        batch_size = X.size(0)
        binary_codes_rep = binary_codes_rep.repeat([batch_size, 1, 1])
        embeddings = self.encoder(X, device)
        embeddings_rep = embeddings.repeat([len(binary_codes_rep[0]), 1, 1]).transpose(0, 1)

        min_codes = torch.pow(binary_codes_rep - embeddings_rep, 2).sum(2)
        sum_dist = 0
        min_codes[:, self.selected_indices] = self.big_number
        selected_indices = []

        for i in range(batch_size):
            local_min = min_codes[i].min(0)
            sum_dist += local_min.values
            selected_indices.append(int(local_min.indices))
            min_codes[:, local_min.indices] = self.big_number

        self.selected_indices += selected_indices

        recon_X = self.decoder(embeddings, device)

        return recon_X, sum_dist, selected_indices


# algorytm regularyzacji jak w VAE
class CIFARVAE4(nn.Module):

    def __init__(self, latent_space_size=1000, c=64):
        super().__init__()
        self.latent_space_size = latent_space_size
        self.c = c
        self.selected_indices = []
        self.big_number = 99999

        self.encoder = CIFAREncoderArchitecture(latent_space_size, c)
        self.decoder = CIFARDecoderArchitecture(latent_space_size, c)

        # distribution parameters
        self.fc_mu = nn.Linear(latent_space_size, latent_space_size)
        self.fc_var = nn.Linear(latent_space_size, latent_space_size)

        # for the gaussian likelihood
        self.log_scale = nn.Parameter(torch.Tensor([0.0]))

    def gaussian_likelihood(self, x_hat, logscale, x):
        scale = torch.exp(logscale)
        mean = x_hat
        dist = torch.distributions.Normal(mean, scale)

        # measure prob of seeing image under p(x|z)
        log_pxz = dist.log_prob(x)
        return log_pxz.sum(dim=(1, 2, 3))

    def kl_divergence(self, z, mu, std):
        # --------------------------
        # Monte carlo KL divergence
        # --------------------------
        # 1. define the first two probabilities (in this case Normal for both)
        p = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(std))
        q = torch.distributions.Normal(mu, std)

        # 2. get the probabilities from the equation
        log_qzx = q.log_prob(z)
        log_pz = p.log_prob(z)

        # kl
        kl = (log_qzx - log_pz)
        kl = kl.sum(-1)
        return kl

    def pretraining_forward(self, X, device):
        # encode x to get the mu and variance parameters
        X_encoded = self.encoder(X, device)
        mu = self.fc_mu(X_encoded).to(device)
        log_var = self.fc_var(X_encoded)

        # sample z from q
        std = torch.exp(log_var / 2)
        q = torch.distributions.Normal(mu, std)
        z = q.rsample()

        # decoded
        x_hat = self.decoder(z, device)

        # kl
        kl = self.kl_divergence(z, mu, std)

        return x_hat, kl

    def forward(self, X, binary_codes_rep, device):
        binary_codes_rep = binary_codes_rep.to(device)

        batch_size = X.size(0)
        binary_codes_rep = binary_codes_rep.repeat([batch_size, 1, 1])
        embeddings = self.encoder(X, device)
        embeddings_rep = embeddings.repeat([len(binary_codes_rep[0]), 1, 1]).transpose(0, 1)

        min_codes = torch.pow(binary_codes_rep - embeddings_rep, 2).sum(2)
        sum_dist = 0
        min_codes[:, self.selected_indices] = self.big_number
        selected_indices = []

        for i in range(batch_size):
            local_min = min_codes[i].min(0)
            sum_dist += local_min.values
            selected_indices.append(int(local_min.indices))
            min_codes[:, local_min.indices] = self.big_number

        self.selected_indices += selected_indices

        recon_X = self.decoder(embeddings, device)

        return recon_X, sum_dist, selected_indices
