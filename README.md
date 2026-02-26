# Progressive NeRF Training with Dynamic Frequency Allocation for Sparse-View Synthesis

## [Project Page](https://github.com/everythoughthelps/progress_and_frequce_allocation_NeRF)


The code is based on [RegNeRF implementation](https://github.com/google-research/google-research/tree/master/regnerf).

![Teaser Image](teaser.jpg)

## About FreeNeRF

NeRF’s performance degrades under sparse view
conditions due to overfitting to limited input data. Recent works
have alleviated this issue by linearly expanding the visible
frequency bands of NeRF’s inputs as training progresses, which
means they allocate equal time to low frequency and high fre-
quency components. However, we observe that learning low fre-
quency components requires less training time, whereas learning
high frequency components demands more. Based on this insight,
we propose a Dynamic Position Encoding (DPE) mask that
allocates additional optimization time to higher frequency bands
as they are gradually activated. To further improve the efficiency
of NeRF training, we introduce a Multi-Stage Training (MST)
paradigm: we generate four RGB image scales via three 2×
downsamplings of training images and NeRF is optimized from
the lowest resolution to the original resolution in the final stage
for high rendering quality. Extensive experiments on the LLFF
and DTU benchmarks demonstrate that our approach not only
synthesizes high-fidelity renderings with only three input views
but also achieves a remarkable 3.1× reduction in training time.

**TL;DR:** We use frequency regularization and occlusion regularization to improve few-shot neural rendering. Both techniques can be implemented with a few lines of code.

## Installation

We recommend to use [Anaconda](https://www.anaconda.com/products/individual) to set up the environment. First, create a new `freenerf` environment: 

```conda create -n freenerf python=3.6.15```

Next, activate the environment:

```conda activate freenerf```

You can then install the dependencies:

```pip install -r requirements.txt```

Finally, install jaxlib with the correct CUDA version. For example, if you have CUDA 11.0 installed, you can run
```
pip install --upgrade pip
pip install --upgrade jaxlib==0.1.68+cuda110 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

## Data
Please follow RegNeRF's [data preparation instructions](https://github.com/google-research/google-research/tree/master/regnerf) to prepare the DTU and LLFF datasets.

## Running the code

### Training an new model

For training a new model from scratch, you need to first need to define your CUDA devices. For example, when having access to 4 GPUs, you can run

```export CUDA_VISIBLE_DEVICES=0,1,2,3```

and then you can start the training process by calling

```python train.py --gin_configs configs/{CONFIG} ```

where you replace `{CONFIG}` with the config you want to use. 

We provide the config files for FreeNeRF, RegNeRF, and our direct baseline mipNeRF in the `configs` folder. In the config files, you might need to adjust the `Config.data_dir` argument pointing to your dataset location. For the DTU dataset, you might further need to adjust the `Config.dtu_mask_path` argument.

We provide the `wandb` interface for logging. You might need to install `wandb` and change the the wandb settings in `inter/configs.py` to fit your own wandb account. 

----
Alternatively, we provide some sample scripts for training our models in the `sample_scripts` folder. For example, you can run

```bash sample_scripts/train_eval_dtu.sh freenerf 3 30```
where `freenerf` is the method name, `3` is the number of shots, and `30` is the scan ID. Please refer to the `sample_scripts` folder for more details.


### Rendering test images

You can render and evaluate test images by running

```python eval.py --gin_configs configs/{CONFIG} ```

where you replace `{CONFIG}` with the config you want to use. Similarly, you can render a camera trajectory (which we used for our videos) by running

```python render.py --gin_configs configs/{CONFIG} ```

## Reproducing the results

Our results are obtained on 4 NVIDIA A40 GPUs. The results can be slightly different across different runs due to the randomness in the training process. For example, in the DTU dataset, we can obtain a PSNR as high as 20.21 dB under the 3-shot setting, compared to 19.92 dB in the paper.

Please find the results and models in this [google drive](https://drive.google.com/drive/folders/1z0cPeVRJYkdFgvlz_75oYrbRsn59-SpA?usp=sharing). Note that these results are reproduced versions and might not strictly be the same as those on our project page. In addition, we use the reg_end_ratio in the provided config files instead of the explicit reg_end iterations in this code.

- [X] We will release the pre-trained models soon.

## Citation

If you find our work useful, please cite it as
```
@InProceedings{Yang2023FreeNeRF,
    author    = {Jiawei Yang and Marco Pavone and Yue Wang},},  
    title     = {FreeNeRF: Improving Few-shot Neural Rendering with Free Frequency Regularization},
    booktitle = {Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2023},
}
```
