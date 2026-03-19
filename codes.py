import numpy as np
import torch


def unpackbits(x, num_bits):
    x = x.reshape([-1, 1])
    mask = 2 ** (num_bits - 1 - np.arange(num_bits).reshape([1, num_bits]))
    return (x & mask).astype(bool).astype(int)


def define_binary_codes(dataset_size,
                        prime_numbers=[3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
                                       83, 89, 97, 101],
                        latent_space_size=1000,
                        substitute_zeros=False):
    binary_codes = np.empty(shape=(dataset_size, 0))
    codes_range = range(0, dataset_size)

    for prime_number in prime_numbers:
        codes = codes_range * np.array(
            prime_number ** np.floor(latent_space_size // len(prime_numbers) * np.log(2) / np.log(prime_number)),
            dtype=np.longlong) % 2 ** latent_space_size // len(prime_numbers)
        codes = np.array(unpackbits(np.array(codes, dtype=np.longlong), latent_space_size // len(prime_numbers)))
        binary_codes = np.concatenate([binary_codes, codes], 1)

    if (substitute_zeros):
        binary_codes[binary_codes == 0] = -1

    return torch.tensor(binary_codes)