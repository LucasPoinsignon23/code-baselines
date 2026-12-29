"""
Context-FID: Frechet distance between TS2Vec representations of real and generated windows.

Adapted from https://github.com/Y-debug-sys/Diffusion-TS/blob/main/Utils/context_fid.py (MIT License).
"""

import scipy
import numpy as np
import torch

from ts2vec_model.ts2vec import TS2Vec


def calculate_fid(act1, act2):
    # ||mu1 - mu2||^2 + tr(S1 + S2 - 2 (S1 S2)^{1/2})
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2)**2.0)
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid

def Context_FID(ori_data, generated_data):
    device = 0 if torch.cuda.is_available() else 'cpu'
    model = TS2Vec(input_dims=ori_data.shape[-1], device=device, batch_size=8, lr=0.001, output_dims=320,
                   max_train_length=3000)
    model.fit(ori_data, verbose=False)
    ori_represenation = model.encode(ori_data, encoding_window='full_series')
    gen_represenation = model.encode(generated_data, encoding_window='full_series')
    idx = np.random.permutation(ori_data.shape[0])
    ori_represenation = ori_represenation[idx]
    gen_represenation = gen_represenation[idx]
    results = calculate_fid(ori_represenation, gen_represenation)
    return results
