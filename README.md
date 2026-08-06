# PyTorch

A hands-on collection of PyTorch examples, organized by difficulty — from tensor basics to GANs, style transfer, and ONNX export. Each folder is a self-contained script (many also have a matching Jupyter notebook) that you can run on its own.

## Structure

```
01-basics/         Core PyTorch workflow (tensors, datasets, training loop, saving/loading)
02-beginner/        Autograd and a minimal CNN
03-intermediate/    CNNs, ResNets, RNNs, LSTMs, and a Variational Autoencoder
04-advanced/         DCGAN, neural style transfer (with a Flask deploy app), and super-resolution + ONNX export
```

### 01-basics

| Folder | What it covers |
|---|---|
| `01-quickstart` | End-to-end PyTorch workflow: load FashionMNIST, define a model, train, and evaluate. |
| `02-tensors` | Creating tensors, tensor attributes, operations, and NumPy interop. |
| `03-dataset-dataloaders` | Building a custom `Dataset` and using `DataLoader` for batching/shuffling. |
| `04-transforms` | Using `torchvision.transforms` (`ToTensor`, `Lambda`, etc.) to preprocess data and labels. |
| `05-neural-network` | Defining an `nn.Module`, picking a device (CUDA/MPS/CPU), and running a forward pass. |
| `06-optim-save-load` | Optimizers, training loops, and saving/loading model weights (including ONNX export). |

### 02-beginner

| Folder | What it covers |
|---|---|
| `01-autograd` | How `requires_grad`, `.backward()`, and gradients work under the hood. |
| `02-neural-networks` | A classic LeNet-style CNN built with `nn.Module`, `Conv2d`, and `Linear` layers. |

### 03-intermediate

| Folder | What it covers |
|---|---|
| `01-convolutional-nn` | A CNN image classifier trained on CIFAR-10. |
| `02-deep-residual-nn` | A ResNet-style network with skip connections. |
| `03-recurrent-nn` | An RNN applied to image classification (treating image rows as a sequence). |
| `04-lstm-network` | An LSTM-based classifier, same sequence-from-image idea as above. |
| `05-var-auto-encode` | A Variational Autoencoder (VAE) trained on MNIST, with CLI args for batch size, epochs, etc. |

### 04-advanced

| Folder | What it covers | Paper |
|---|---|---|
| `01-adversarial-network` | A DCGAN (Generator + Discriminator) that learns to generate images from noise. Config-driven via `config.yaml`. | Radford et al., *Unsupervised Representation Learning with Deep Convolutional GANs* (2015) — [arxiv.org/abs/1511.06434](https://arxiv.org/abs/1511.06434) |
| `02-neural-style-transfer` | Full neural style transfer pipeline: training (`train.py`), stylizing images (`stylize.py`), ONNX model weights, and a Flask web app (`deploy/`) to serve it. See `neural-style-transfer-full-explained.md` for a deep dive. | Gatys et al., *A Neural Algorithm of Artistic Style* (2015) — [arxiv.org/abs/1508.06576](https://arxiv.org/abs/1508.06576). This implementation follows the faster feed-forward approach from Johnson et al., *Perceptual Losses for Real-Time Style Transfer and Super-Resolution* (2016) — [arxiv.org/abs/1603.08155](https://arxiv.org/abs/1603.08155) |
| `03-super-resolution-onnx` | A super-resolution CNN (`PixelShuffle`-based) exported to ONNX. | Shi et al., *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network* (2016) — [arxiv.org/abs/1609.05158](https://arxiv.org/abs/1609.05158) |

A full written walkthrough of the `04-advanced` projects (GAN, style transfer, super-resolution) is available in [`04-advanced/advanced_guide.md`](04-advanced/advanced_guide.md).

## Requirements

Most examples only need:

```
torch
torchvision
numpy
matplotlib
tqdm
```

The **neural style transfer** project has its own dependencies:

```bash
pip install -r 04-advanced/02-neural-style-transfer/requirements.txt
# for the Flask deploy app:
pip install -r 04-advanced/02-neural-style-transfer/deploy/requirements-deploy.txt
```

Install the common set with:

```bash
pip install torch torchvision numpy matplotlib tqdm pandas
```

> GPU is optional — every script auto-detects CUDA/MPS and falls back to CPU.

## Running an example

Each folder is standalone. Run the script directly:

```bash
cd 01-basics/01-quickstart
python main.py
```

or open the matching `main.ipynb` in Jupyter for examples that have a notebook version (all of `01-basics` and `02-beginner/01-autograd`).

Dataset-based examples (FashionMNIST, CIFAR-10, MNIST) will auto-download data into a local `data/` folder on first run.

To try the style-transfer web app:

```bash
cd 04-advanced/02-neural-style-transfer/deploy
pip install -r requirements-deploy.txt
python app.py
```

## License

No license file is included in this repository. Add one if you plan to share or reuse this code publicly.
