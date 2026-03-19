# nn-cl-map
## Neural networks that map indices to images
Abstract. Artificial neural networks for years have been the most effective machine lear-
ning technique used to model complex patterns and prediction problems. Deep neural
network algorithms are inspired by the processing of the human brain, but unlike the
human brain, they can accumulate knowledge related to several tasks only when data
is presented simultaneously. Attempts to expand this knowledge without focusing on
previously learned tasks result in catastrophic forgetting. In response to these problems,
the field of machine learning called continual learning has evolved. It focuses on de-
veloping architectures that can continuously gather information about different tasks
without having to re-train models from scratch. One of the fastest-growing methods of
counteracting catastrophic forgetting are the so-called generative rehearsal models, for
which there is no need to store training data in raw format in memory. They consist in
recreating reconstructed examples from previously seen data batches and their multiple
uses with new data during retraining. Many of these models are based on the autoen-
coder architecture. These include a tool called BinPlay [1], which proposes to encode
past samples into pre-computed binary codes that live in the binary latent space of the
autoencoder. The performance of the tool is closely related to the ability of the decoder to
reconstruct the original input data as faithfully as possible based on the associated codes
from the latent space. On the other hand, the quality of the samples reproduced by the
decoder is influenced by the method of mapping the codes to the data. The engineering
thesis discusses several such methods of mapping binary codes to training data in the
form of pictures, which were then compared for the impact on decoder performance using
two large benchmark datasets.

Keywords: continual learning, catastrophic forgetting, mapping indices to images, binary
neural hashing, generative rehearsal, image reconstruction, autoencoder
