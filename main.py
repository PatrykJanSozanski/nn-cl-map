import torch
import matplotlib.pyplot as plt
from architectures import CIFARDecoderArchitecture, CIFARVAE, CIFARVAE2, CIFARVAE4, CIFARVAE3
from codes import define_binary_codes
from training import train_decoder, train_VAE, train_VAE34, load_checkpoint
from utils import load_CIFAR10, show_results, show_comparision

images10 = load_CIFAR10()
images10 = images10[:2000]
binary_codes10 = define_binary_codes(dataset_size=len(images10),
                                   latent_space_size=1000,
                                   substitute_zeros=True)

dataset10 = [(binary_code, image) for (binary_code, image) in zip(binary_codes10, images10)]

# Training

# no mapping

nm_decoder = CIFARDecoderArchitecture()

# no pre-training
# training decoder

print(nm_decoder)

nm_d_model, nm_loss = train_decoder(nm_decoder, dataset10, epochs=200, batch_size=40, verbose=1,
                                    checkpoint_url="./models/nm/")

nm_d_model100, nm_loss100, _ = load_checkpoint("./models/nm/100.pth")

nm_d_model200, nm_loss200, _ = load_checkpoint("./models/nm/200.pth")

nm_models = [nm_d_model100, nm_d_model200]

show_comparision(images10[:10], nm_models, binary_codes10[:10], save_path="./results/nm_results.png")

# greedy mapping

g_vae = CIFARVAE()

# pre-training

print(g_vae)

g_v_model, g_dataset_w_codes = train_VAE(g_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

g_decoder = g_v_model.decoder

print(g_decoder)

g_d_model, g_loss = train_decoder(g_decoder, g_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                     checkpoint_url="./models/g/")

g_imgs = []
g_codes = []
for c, im in g_dataset_w_codes:
  g_imgs.append(im)
  g_codes.append(c)
g_codes=torch.stack(g_codes)
g_imgs=torch.stack(g_imgs)

g_d_model100, g_loss100, _ = load_checkpoint("./models/g/100.pth")

g_d_model200, g_loss200, _ = load_checkpoint("./models/g/200.pth")

g_models = [g_d_model100, g_d_model200]

show_comparision(g_imgs[:10], g_models, g_codes[:10], save_path="./results/g_results.png")

# n-sphere mapping

h_vae = CIFARVAE2()

# pre-training

print(h_vae)

h_v_model, h_dataset_w_codes = train_VAE(h_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

h_decoder = h_v_model.decoder

print(h_decoder)

h_d_model, h_loss = train_decoder(h_decoder, h_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                        checkpoint_url="./models/h/")

h_imgs = []
h_codes = []
for c, im in h_dataset_w_codes:
  h_imgs.append(im)
  h_codes.append(c)
h_codes=torch.stack(h_codes)
h_imgs=torch.stack(h_imgs)

h_d_model100, h_loss100, _ = load_checkpoint("./models/h/100.pth")

h_d_model200, h_loss200, _ = load_checkpoint("./models/h/200.pth")

h_models = [h_d_model100, h_d_model200]

show_comparision(h_imgs[:10], h_models, h_codes[:10], save_path="./results/h_results.png")

# VAE-like mapping

# typical VAE

tv_vae = CIFARVAE4()

# pre-training

print(tv_vae)

tv_v_model, tv_dataset_w_codes = train_VAE34(tv_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

tv_decoder = tv_v_model.decoder

print(tv_decoder)

tv_d_model100, tv_loss100 = train_decoder(tv_decoder, tv_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                    checkpoint_url="./models/tv/")

tv_imgs = []
tv_codes = []
for c, im in tv_dataset_w_codes:
  tv_imgs.append(im)
  tv_codes.append(c)
tv_codes=torch.stack(tv_codes)
tv_imgs=torch.stack(tv_imgs)

tv_d_model100, tv_loss100, _ = load_checkpoint("./models/tv/100.pth")

tv_d_model200, tv_loss200, _ = load_checkpoint("./models/tv/200.pth")

tv_models = [tv_d_model100, tv_d_model200]

show_comparision(tv_imgs[:10], tv_models, tv_codes[:10], save_path="./results/tv_results.png")

# std_c = 0.5

v_vae = CIFARVAE3()

# pre-training

print(v_vae)

v_v_model, v_dataset_w_codes = train_VAE34(v_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

v_decoder = v_v_model.decoder

print(v_decoder)

v_d_model100, v_loss100 = train_decoder(v_decoder, v_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                        checkpoint_url="./models/v/")

v_imgs = []
v_codes = []
for c, im in v_dataset_w_codes:
  v_imgs.append(im)
  v_codes.append(c)
v_codes=torch.stack(v_codes)
v_imgs=torch.stack(v_imgs)

v_d_model100, v_loss100, _ = load_checkpoint("./models/v/100.pth")

v_d_model200, v_loss200, _ = load_checkpoint("./models/v/200.pth")

v_models = [v_d_model100, v_d_model200]

show_comparision(v_imgs[:10], v_models, v_codes[:10], save_path="./results/v_results.png")

# std_c = 0.6

v06_vae = CIFARVAE3(std_c=0.6)

# pre-training

print(v06_vae)

v06_v_model, v06_dataset_w_codes = train_VAE34(v06_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

v06_decoder = v06_v_model.decoder

print(v06_decoder)

v06_d_model100, v06_loss100 = train_decoder(v06_decoder, v06_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                      checkpoint_url="./models/v06/")

v06_imgs = []
v06_codes = []
for c, im in v06_dataset_w_codes:
  v06_imgs.append(im)
  v06_codes.append(c)
v06_codes=torch.stack(v06_codes)
v06_imgs=torch.stack(v06_imgs)

v06_d_model100, v06_loss100, _ = load_checkpoint("./models/v06/100.pth")

v06_d_model200, v06_loss200, _ = load_checkpoint("./models/v06/200.pth")

v06_models = [v06_d_model100, v06_d_model200]

show_comparision(v06_imgs[:10], v06_models, v06_codes[:10], save_path="./results/v06_results.png")

# std_c = 0.7

v07_vae = CIFARVAE3(std_c=0.7)

# pre-training

print(v07_vae)

v07_v_model, v07_dataset_w_codes = train_VAE34(v07_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

v07_decoder = v07_v_model.decoder

print(v07_decoder)

v07_d_model100, v07_loss100 = train_decoder(v07_decoder, v07_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                      checkpoint_url="./models/v07/")

v07_imgs = []
v07_codes = []
for c, im in v07_dataset_w_codes:
  v07_imgs.append(im)
  v07_codes.append(c)
v07_codes=torch.stack(v07_codes)
v07_imgs=torch.stack(v07_imgs)

v07_d_model100, v07_loss100, _ = load_checkpoint("./models/v07/100.pth")

v07_d_model200, v07_loss200, _ = load_checkpoint("./models/v07/200.pth")

v07_models = [v07_d_model100, v07_d_model200]

show_comparision(v07_imgs[:10], v07_models, v07_codes[:10], save_path="./results/v07_results.png")

# std_c = 0.8

v08_vae = CIFARVAE3(std_c=0.8)

# pre-training

print(v08_vae)

v08_v_model, v08_dataset_w_codes = train_VAE34(v08_vae, images10, binary_codes10, epochs=50, batch_size=40, verbose=1)

# training decoder

v08_decoder = v08_v_model.decoder

print(v08_decoder)

v08_d_model100, v08_loss100 = train_decoder(v08_decoder, v08_dataset_w_codes, epochs=200, batch_size=40, verbose=1,
                                      checkpoint_url="./models/v08/")

v08_imgs = []
v08_codes = []
for c, im in v08_dataset_w_codes:
  v08_imgs.append(im)
  v08_codes.append(c)
v08_codes=torch.stack(v08_codes)
v08_imgs=torch.stack(v08_imgs)

v08_d_model100, v08_loss100, _ = load_checkpoint("./models/v08/100.pth")

v08_d_model200, v08_loss200, _ = load_checkpoint("./models/v08/200.pth")

v08_models = [v08_d_model100, v08_d_model200]

show_comparision(v08_imgs[:10], v08_models, v08_codes[:10], save_path="./results/v08_results.png")

# learning curves

plt.figure(figsize=(14, 8))
plt.plot(nm_loss200)
plt.plot(g_loss200)
plt.plot(g_loss200)
plt.plot(v_loss200)
plt.plot(v06_loss200)
plt.plot(v07_loss200)
plt.plot(v08_loss200)
plt.plot(tv_loss200)
plt.legend(["NM", "G", "H", "V-0.5", "V-0.6", "V-0.7", "V-0.8", "TV"])
plt.title("Learning Curves")
plt.xlabel("Epochs")
plt.ylabel("Average Loss")
plt.grid()
plt.savefig("./results/learning_curves200.png")
plt.show()

plt.figure(figsize=(14, 8))
plt.plot(nm_loss200[100:])
plt.plot(g_loss200[100:])
plt.plot(g_loss200[100:])
plt.plot(v_loss200[100:])
plt.plot(v06_loss200[100:])
plt.plot(v07_loss200[100:])
plt.plot(v08_loss200[100:])
plt.plot(tv_loss200[100:])
plt.legend(["NM", "G", "H", "V-0.5", "V-0.6", "V-0.7", "V-0.8", "TV"])
plt.title("Learning Curves")
plt.xlabel("Epochs")
plt.ylabel("Average Loss")
plt.grid()
plt.savefig("./results/learning_curves100.png")
plt.show()

plt.figure(figsize=(14, 8))
plt.plot(nm_loss200[150:])
plt.plot(g_loss200[150:])
plt.plot(h_loss200[150:])
plt.plot(v_loss200[150:])
plt.plot(v06_loss200[150:])
plt.plot(v07_loss200[150:])
plt.plot(v08_loss200[150:])
plt.plot(tv_loss200[150:])
plt.legend(["NM", "G", "H", "V-0.5", "V-0.6", "V-0.7", "V-0.8", "TV"])
plt.title("Learning Curves")
plt.xlabel("Epochs")
plt.ylabel("Average Loss")
plt.grid()
plt.savefig("./results/learning_curves50.png")
plt.show()