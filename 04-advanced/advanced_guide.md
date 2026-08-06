# PyTorch "04-advanced" Repo — Full Explanation

Your zip has **3 independent projects**. Each one teaches a different classic deep-learning idea:

| # | Folder | Idea | Task |
|---|--------|------|------|
| 1 | `01-adversarial-network` | **GAN** (DCGAN) | Generate fake images from random noise |
| 2 | `02-neural-style-transfer` | **Style Transfer** | Repaint a photo in the style of a painting |
| 3 | `03-super-resolution-onnx` | **Super-Resolution + ONNX export** | Make a small image bigger/sharper |

---

## 1. `01-adversarial-network` — GAN (Generative Adversarial Network)

### The idea
A GAN is **two networks fighting each other**:

- **Generator (G):** takes random noise `z` and tries to turn it into a realistic image.
- **Discriminator (D):** looks at an image and guesses "real" (from dataset) or "fake" (from G).

They train together. G gets better at fooling D, D gets better at catching G. Over many rounds, G learns to produce convincing images. This is the DCGAN paper (`em.md` points to it: *arxiv.org/abs/1511.06434*).

### The files
- `config.yaml` — all hyperparameters (dataset, image size, learning rate, noise vector size `nz`, epochs...). Nothing is hardcoded in `main.py`; it's all read from here.
- `nets/nn.py` — defines `Generator` and `Discriminator`.
- `main.py` — the training loop.

### `Generator` (nets/nn.py)
Input: a random vector `z` of size `nz=100` (shape `[batch, 100, 1, 1]`) — pure noise.
Output: a `64x64` image.

It's a stack of `ConvTranspose2d` (a.k.a. "deconvolution" — upsampling convolution) layers, each one doubling the spatial size:

```
noise (100,1,1)
 → ConvTranspose2d → 4x4
 → ConvTranspose2d → 8x8
 → ConvTranspose2d → 16x16
 → ConvTranspose2d → 32x32
 → ConvTranspose2d → 64x64  (final: Tanh squashes pixels to [-1, 1])
```
Every layer except the last uses `BatchNorm2d` + `ReLU`. This exact recipe (ConvTranspose → BatchNorm → ReLU, Tanh at the end) is the standard DCGAN generator architecture.

### `Discriminator` (nets/nn.py)
This is the mirror image: a normal CNN image classifier.
Input: a `64x64` image. Output: single number between 0 and 1 (probability "this is real").

```
image (64x64)
 → Conv2d → 32x32
 → Conv2d → 16x16
 → Conv2d → 8x8
 → Conv2d → 4x4
 → Conv2d → 1x1 (single number, Sigmoid)
```
Uses `LeakyReLU(0.2)` instead of ReLU (standard trick for GAN discriminators — avoids "dead neurons").

### The training loop (`main.py`, lines ~128–184)
Each batch does two separate updates:

**Step 1 — Train D** (make it better at telling real vs fake):
```python
output = netD(real)              # D sees real images, should say "1"
errD_real = criterion(output, label=1)

fake = netG(noise)               # G makes fake images
output = netD(fake.detach())     # D sees fakes, should say "0"
errD_fake = criterion(output, label=0)

errD = errD_real + errD_fake
optimizerD.step()
```
Note `.detach()` — this stops gradients from flowing back into G during D's update. We don't want to train G here.

**Step 2 — Train G** (make it better at fooling D):
```python
output = netD(fake)              # note: NOT detached this time
errG = criterion(output, label=1)   # G "wants" D to say these fakes are real
optimizerG.step()
```
This is the core trick of adversarial training: G's loss is literally "did I fool the discriminator?"

Both use `BCELoss` (binary cross-entropy) since D outputs a probability.

Every 100 steps it saves sample images so you can visually watch the generator improve over epochs. At the end of each epoch, both models are checkpointed to disk.

### How to actually learn from this one
Run it on `mnist` (already set in `config.yaml`) — it's small and trains fast on CPU. Watch `outputs/fake_samples_epoch_XXX.png` — early epochs = random noise blobs, by epoch ~10-15 you should see recognizable digits forming.

---

## 2. `02-neural-style-transfer` — Fast Neural Style Transfer

### The idea
Take a **content image** (e.g. a photo of a person) and repaint it in the **style** of a painting (e.g. Van Gogh's Starry Night), while keeping the original photo's content recognizable.

There are two very different ways people do this:
- **Slow/original method (Gatys et al.)**: optimize the *pixels themselves* for every single image — slow (minutes per image).
- **Fast method (this repo, Johnson et al. "Perceptual Losses")**: train one small CNN *per style* that transforms any photo instantly (milliseconds). This repo does the fast version.

### The trick: use a pretrained classifier as a "judge," not for classifying
Both content and style are measured using a frozen, pretrained **VGG16** network (never trained here — just used to extract features). The key insight: layers of an image classifier naturally encode useful information —
- Early/mid layers → capture **texture/style** (via a *Gram matrix* — see below)
- Deeper layers → capture **content/structure** (what objects are where)

### The files
- `model.py` — two networks: `TransformerNet` (the one that actually gets trained) and `VGG16` (frozen feature extractor / "judge").
- `utils.py` — image loading, gram matrix computation.
- `train.py` — trains one `TransformerNet` per style image.
- `stylize.py` — runs a trained model on a new photo (also supports ONNX export/inference).

### `TransformerNet` (model.py) — the network you actually train
This is the network that does the stylizing at inference time. Structure (an "encoder → residual → decoder" / autoencoder shape):

```
image (256x256x3)
 → Conv (downsample) → 256x256
 → Conv stride 2 → 128x128
 → Conv stride 2 → 64x64
 → 5x ResidualBlock (keeps size, refines features)
 → Upsample+Conv → 128x128
 → Upsample+Conv → 256x256
 → Conv → 256x256x3  (stylized output image)
```
- `InstanceNorm2d` instead of `BatchNorm2d` — this is a well-known trick specific to style transfer: it normalizes each image independently, which produces much better stylization than BatchNorm.
- `ConvLayer` uses `ReflectionPad2d` + regular `Conv2d`, and for upsampling it does `interpolate(nearest) → conv` **instead of** `ConvTranspose2d`. The code comment explains why: ConvTranspose2d causes a "checkerboard artifact" pattern — this nearest-upsample-then-conv trick avoids it.

> ⚠️ **Small bug worth knowing about:** in `ResidualBlock.forward()` (model.py, lines 103–108), residual is added *twice*:
> ```python
> out = out + residual
> return out + residual
> ```
> A correct residual block should only add it once (`return out + residual`). This is likely a copy-paste slip, not intentional. Worth fixing if you train your own model from this code — it changes the effective signal magnitude flowing through each block.

### `VGG16` (model.py) — the frozen "judge," never trained
Loads pretrained ImageNet weights and is chopped into 4 "slices," each returning the activation after a certain ReLU layer (`relu1_2`, `relu2_2`, `relu3_3`, `relu4_3`). `requires_grad=False` means it's frozen — gradients pass *through* it to update `TransformerNet`, but VGG's own weights never change.

### The two losses (`train.py`, `utils.py`)
**Content loss** — "does the output still look like the same photo?"
```python
content_loss = MSE(features_transformed.relu2_2, features_original.relu2_2)
```
Compare VGG features (not raw pixels!) of the output vs. the original photo, at one mid-level layer.

**Style loss** — "does the output have the same texture/color patterns as the style image?"
```python
gram_style = [gram_matrix(y) for y in vgg(style_image)]
...
style_loss = sum(MSE(gram_matrix(features_transformed[layer]), gram_style[layer]) for each of 4 layers)
```
A **Gram matrix** (`utils.gram_matrix`) measures *correlations between feature channels*, ignoring spatial position — this captures "texture" (e.g. "these colors/patterns tend to co-occur") without caring exactly where in the image they occur. That's the whole trick that makes style transfer work.

```python
total_loss = content_weight * content_loss + style_weight * style_loss
total_loss.backward()
optimizer.step()   # only TransformerNet's weights get updated
```

Notice: only `TransformerNet` has an optimizer. VGG is only used to compute the loss, it never gets `.step()`'d.

### Training vs. inference
- `train.py`: needs a folder of many training photos (e.g. COCO dataset) + one style image. Produces one `.pth` file per style (that's why `weights/` has `mosaic.onnx`, `candy.onnx`, `udnie.onnx`, `rain-princess.onnx` — 4 separately trained models, one per painting).
- `stylize.py`: loads one of those trained `.pth`/`.onnx` files and applies it to any new photo — this is instant (single forward pass, no training).
- `deploy/` folder wraps this in a small Flask web app (`app.py` + `templates/index.html`) so you can upload a photo through a browser and get a stylized result back.

### How to actually learn from this one
You don't need to train it — the 4 pretrained `.onnx` weights are already included. Try:
```bash
python stylize.py --content-image images/content-images/amber.jpg --model weights/mosaic.onnx --output-image out.jpg
```
(swap `mosaic.onnx` for `candy.onnx`, `udnie.onnx`, `rain-princess.onnx` to compare styles)

---

## 3. `03-super-resolution-onnx` — Upscaling + ONNX Export

### The idea
Given a small/blurry image, produce a bigger, sharper version. Unlike the other two, this is a **single self-contained script** that also shows the full "train → export to ONNX → run with ONNX Runtime" pipeline.

### `SuperResolutionNet` (main.py)
```
input (1 channel, e.g. 224x224)
 → Conv2d(1→64, k=5) + ReLU
 → Conv2d(64→64, k=3) + ReLU
 → Conv2d(64→32, k=3) + ReLU
 → Conv2d(32→9, k=3)              # 9 = upscale_factor² = 3²
 → PixelShuffle(upscale_factor=3) → output (672x672)
```
**Why 1 channel, and why only `Y`?** Color images are usually stored as RGB, but this model converts to **YCbCr** color space instead:
- `Y` = brightness/luminance (this is what the network upscales — human eyes are most sensitive to detail here)
- `Cb`, `Cr` = color info — just resized with simple bicubic interpolation, not run through the network at all (see bottom of `main.py`)

This is a real practical trick: it makes the network 3x smaller/faster since it only processes 1 channel instead of 3, with little visible quality loss.

**`PixelShuffle` — the key upscaling trick.** Instead of upsampling early and doing expensive convolutions on a big image, this network does all its convolutions on the *small* image, and only at the very last step rearranges pixels to make it bigger:
- Last conv produces `upscale_factor² = 9` channels at the *original* small resolution.
- `PixelShuffle(3)` takes those 9 channels at each pixel location and rearranges them into a `3x3` block of pixels — turning `9 channels @ HxW` into `1 channel @ 3H x 3W`.
This is much cheaper than deconvolution and avoids checkerboard artifacts.

### The rest of the script does 3 things in sequence:
1. **Load pretrained weights** from a URL (`model_zoo.load_url`) — no training here, it's already trained.
2. **Export to ONNX** (`torch.onnx.export`) — ONNX is a portable model format so this model can later run outside PyTorch (e.g. mobile apps, `onnxruntime`, browsers). `dynamic_axes` lets the exported model accept any batch size.
3. **Verify + run inference with `onnxruntime`** — loads the exported `.onnx` file back and checks its output matches PyTorch's output (`np.testing.assert_allclose`), then feeds it a real cat photo, converts to YCbCr, runs the `Y` channel through the ONNX model, and recombines with the original `Cb`/`Cr` channels to produce the final upscaled color image.

> Note: this script references `../../../cat_224x224.jpg` and uses an undefined variable `torch_out` in the `assert_allclose` call (should be `onnx_model`, the earlier forward-pass output) — this file looks copied directly from the official PyTorch ONNX tutorial and has a couple of loose ends if you try to run it as-is.

### How to actually learn from this one
This one is best read top-to-bottom as a script, not run blindly — it's really a tutorial on **ONNX export**, with super-resolution as the example task. If you want to run it, fix the `torch_out` → `onnx_model` reference and supply a real 224x224 image at that path.

---

## Suggested learning order
1. **Super-resolution** first — smallest, single file, teaches you Conv2d/ReLU basics + the ONNX export pattern.
2. **GAN** second — introduces the "two networks, two loss functions" pattern and `ConvTranspose2d`.
3. **Style transfer** last — combines ideas from both (CNN feature extraction + a frozen "judge" network) and adds the Gram-matrix trick — most conceptually advanced of the three.

If you want, tell me which of the three you want to go deeper on (e.g. "explain backprop step in GAN training line by line" or "let's actually run the super-resolution script together") and I'll walk through it interactively.
