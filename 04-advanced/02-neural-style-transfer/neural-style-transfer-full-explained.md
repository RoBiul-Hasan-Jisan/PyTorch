# `02-neural-style-transfer` — FULL Line-by-Line Explanation

Every file in this folder, explained line by line. Files covered:
`model.py` → `utils.py` → `train.py` → `stylize.py` → `deploy/inference.py` → `deploy/app.py` → `deploy/templates/index.html`

---

## 1. `model.py` — the neural networks

### `ConvLayer` (lines 61–88)

```python
class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, upsample=None):
        super().__init__()
        self.upsample = upsample
        reflection_padding = kernel_size // 2
        self.reflection_pad = torch.nn.ReflectionPad2d(reflection_padding)
        self.conv2d = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride)
```
- This is a reusable building block used everywhere else in the file — a "smart" convolution layer.
- `reflection_padding = kernel_size // 2`: e.g. for a 3x3 kernel, pad by 1 on each side; for a 9x9 kernel, pad by 4. This keeps the output spatial size predictable.
- `ReflectionPad2d`: instead of padding with zeros (which creates a visible dark border artifact at image edges), it *mirrors* the edge pixels outward. Much better for images.
- `self.conv2d`: a plain convolution, but with **no built-in padding** (`padding=0` default) — because padding is handled separately above by the reflection pad.

```python
    def forward(self, x):
        x_in = x
        if self.upsample is not None:
            x_in = torch.nn.functional.interpolate(x_in, mode='nearest', scale_factor=self.upsample)
        out = self.reflection_pad(x_in)
        out = self.conv2d(out)
        return out
```
- If `upsample` was given (e.g. `upsample=2`), first make the image 2x bigger using **nearest-neighbor interpolation** (just duplicates pixels, no learning involved).
- Then pad, then convolve.
- Why not just use `ConvTranspose2d` to upsample? The docstring says it directly: `ConvTranspose2d` produces checkerboard artifacts (http://distill.pub/2016/deconv-checkerboard/). "Upsample then convolve" avoids that pattern.

### `ResidualBlock` (lines 91–108)

```python
class ResidualBlock(torch.nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.conv1 = ConvLayer(planes, planes, kernel_size=3, stride=1)
        self.in1 = torch.nn.InstanceNorm2d(planes, affine=True)
        self.conv2 = ConvLayer(planes, planes, kernel_size=3, stride=1)
        self.in2 = torch.nn.InstanceNorm2d(planes, affine=True)
        self.relu = torch.nn.ReLU()
```
- `planes` = number of channels going in **and** out (residual blocks don't change channel count, so image can be added back to itself).
- `InstanceNorm2d(affine=True)`: normalizes each image in the batch *independently* (unlike BatchNorm, which normalizes across the whole batch). `affine=True` means it has learnable scale/shift parameters after normalizing. This specific choice (InstanceNorm over BatchNorm) is a well-known trick from the style-transfer literature — it removes instance-specific contrast information that would otherwise leak into style loss, and empirically produces cleaner stylization.

```python
    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = out + residual
        return out + residual
```
- Save the input as `residual` (this is the classic ResNet "skip connection" pattern).
- Conv → norm → ReLU → Conv → norm (no ReLU on the second one — standard for residual blocks).
- `out = out + residual` — add the original input back. This is the whole point of a residual block: instead of forcing each block to learn a full transformation from scratch, it only has to learn the *difference* (residual) from the input. This makes deep networks much easier to train.
- **Bug:** `return out + residual` adds `residual` a **second time**. The correct version should just be `return out`. This means the true forward pass is `out + 2*residual`, not `out + residual`. It's not fatal — the network can still train and produce decent results since InstanceNorm/weights compensate somewhat — but it's not the architecture the authors intended, and if you're implementing your own version, fix it to a single addition.

### `TransformerNet` (lines 8–58) — the network that actually gets trained/saved

```python
    def __init__(self):
        super().__init__()
        filters = [3, 32, 64, 128]

        self.conv1 = ConvLayer(filters[0], filters[1], kernel_size=9, stride=1)
        self.in1 = torch.nn.InstanceNorm2d(filters[1], affine=True)

        self.conv2 = ConvLayer(filters[1], filters[2], kernel_size=3, stride=2)
        self.in2 = torch.nn.InstanceNorm2d(filters[2], affine=True)

        self.conv3 = ConvLayer(filters[2], filters[3], kernel_size=3, stride=2)
        self.in3 = torch.nn.InstanceNorm2d(filters[3], affine=True)
```
- `filters = [3, 32, 64, 128]`: channel counts at each stage — 3 (RGB input) → 32 → 64 → 128.
- `conv1`: big 9x9 kernel, stride 1 — keeps spatial size the same, just extracts low-level features (edges, colors) from RGB. 3 → 32 channels.
- `conv2`: stride 2 halves the spatial size (e.g. 256x256 → 128x128), 32 → 64 channels. This is the "encoder" — compressing spatial info into more channels.
- `conv3`: stride 2 again (128x128 → 64x64), 64 → 128 channels.

```python
        self.res1 = ResidualBlock(filters[3])
        self.res2 = ResidualBlock(filters[3])
        self.res3 = ResidualBlock(filters[3])
        self.res4 = ResidualBlock(filters[3])
        self.res5 = ResidualBlock(filters[3])
```
- 5 residual blocks in a row, all operating at 128 channels, at the smallest spatial resolution (e.g. 64x64). This is where most of the actual "thinking"/transformation happens — it's the bottleneck of an encoder-decoder (autoencoder) shape.

```python
        self.upsample_conv1 = ConvLayer(filters[3], filters[2], kernel_size=3, stride=1, upsample=2)
        self.in4 = torch.nn.InstanceNorm2d(filters[2], affine=True)

        self.upsample_conv2 = ConvLayer(filters[2], filters[1], kernel_size=3, stride=1, upsample=2)
        self.in5 = torch.nn.InstanceNorm2d(filters[1], affine=True)

        self.upsample_conv3 = ConvLayer(filters[1], filters[0], kernel_size=9, stride=1)
        self.relu = torch.nn.ReLU()
```
- Mirror of the encoder: `upsample_conv1` doubles spatial size back up (64→128) while going 128→64 channels; `upsample_conv2` doubles again (128→256) while going 64→32 channels.
- `upsample_conv3`: final 9x9 conv, no upsampling, 32 → 3 channels (back to RGB). No activation here — the raw output goes straight out (see `forward`).

```python
    def forward(self, x):
        y = self.relu(self.in1(self.conv1(x)))
        y = self.relu(self.in2(self.conv2(y)))
        y = self.relu(self.in3(self.conv3(y)))

        y = self.res1(y)
        y = self.res2(y)
        y = self.res3(y)
        y = self.res4(y)
        y = self.res5(y)

        y = self.relu(self.in4(self.upsample_conv1(y)))
        y = self.relu(self.in5(self.upsample_conv2(y)))

        y = self.upsample_conv3(y)
        return y
```
- Straightforward: conv → norm → relu, three times, downsampling each time. Then five residual blocks back to back. Then upsample-conv → norm → relu, twice. Then a final conv with **no normalization, no activation** — the raw pixel-value output. (Note `stylize.py`'s `save_image` clamps this to `[0, 255]` afterward, so the network is expected to roughly output values in that pixel range, learned implicitly through training, not via a `Tanh`/`Sigmoid` — unlike the GAN generator you saw in project 1, which explicitly used `Tanh`.)

### `VGG16` (lines 111–151) — frozen feature extractor, the "judge"

```python
    def __init__(self, requires_grad=False):
        super().__init__()
        vgg_pretrained_features = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
```
- Downloads (or loads cached) VGG16 weights pretrained on ImageNet classification. `.features` grabs only the convolutional part (drops the final classifier layers — we don't care about "what class is this," only the intermediate representations).

```python
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()

        for x in range(4):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(4, 9):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(9, 16):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(16, 23):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
```
- Chops VGG16's 23 layers into 4 chunks. Each chunk ends right after a specific ReLU activation (`relu1_2`, `relu2_2`, `relu3_3`, `relu4_3` — the naming follows the original VGG paper's layer-naming convention: "block1, conv2, then ReLU" etc).
- Why these specific cut points? Because the original fast-style-transfer paper (Johnson et al., building on Gatys et al.) empirically found these 4 layers give a good mix of low-level texture (early layers) to higher-level structure (later layers) for computing style/content loss.

```python
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False
```
- Freezes every weight. VGG never updates during training — it's only a fixed measuring instrument.

```python
    def forward(self, x):
        h = self.slice1(x); relu1_2 = h
        h = self.slice2(h); relu2_2 = h
        h = self.slice3(h); relu3_3 = h
        h = self.slice4(h); relu4_3 = h
        outputs = namedtuple("Outputs", ['relu1_2', 'relu2_2', 'relu3_3', 'relu4_3'])
        return outputs(relu1_2, relu2_2, relu3_3, relu4_3)
```
- Runs the image through all 4 chunks sequentially, saving the intermediate output after each chunk.
- Returns all 4 activations at once, bundled in a `namedtuple` so callers can do `features.relu2_2` instead of `features[1]` — more readable.

---

## 2. `utils.py` — image handling + the Gram matrix

```python
def train_transform(image_size):
    _transform = v2.Compose([
        v2.ToImage(),
        v2.Resize(image_size),
        v2.CenterCrop(image_size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.0, 0.0, 0.0], std=[1/255.0, 1/255.0, 1/255.0])
    ])
    return _transform
```
- Used only during training, on the big folder of training photos.
- `Resize` then `CenterCrop` to the same `image_size` — guarantees every training image is an exact square of consistent size (needed for batching).
- `ToDtype(float32, scale=True)`: converts image from `uint8 [0,255]` to `float32 [0.0, 1.0]`.
- `Normalize(mean=[0,0,0], std=[1/255, 1/255, 1/255])`: this is a slightly unusual way of writing "multiply by 255." Combined with the previous step (which already divided by 255 via `scale=True`), the net effect is: `((x/255) - 0) / (1/255) = x`. **So this actually just puts pixel values back to `[0, 255]` as float32.** That's intentional — `TransformerNet` is designed to work in raw `[0,255]` pixel space, not the `[0,1]` or `[-1,1]` ranges you often see elsewhere.

```python
def style_transform():
    _transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.0, 0.0, 0.0], std=[1/255.0, 1/255.0, 1/255.0])
    ])
    return _transform

content_transform = style_transform()
```
- Same idea, but no resize/crop — used for the one style image and for stylizing arbitrary-sized photos at inference time (`stylize.py`). `content_transform` is just an alias of the same function, used in `stylize.py`.

```python
def load_image(filename, size=None, scale=None):
    img = Image.open(filename).convert('RGB')
    if size is not None:
        img = img.resize((size, size), Image.ANTIALIAS)
    elif scale is not None:
        img = img.resize((int(img.size[0]/scale), int(img.size[1]/scale)), Image.ANTIALIAS)
    return img
```
- Loads an image file with PIL, forces RGB (drops alpha channel if present).
- `size`: resize to an exact square (used for the style image).
- `scale`: shrink by a factor instead (used for content images in `stylize.py`, so you can downscale a huge photo before stylizing it).
- **Compatibility note:** `Image.ANTIALIAS` was removed in Pillow ≥10 (renamed to `Image.LANCZOS` / `Image.Resampling.LANCZOS`). If you're on a recent Pillow version, this line will crash — swap it for `Image.LANCZOS`.

```python
def save_image(filename, data):
    img = data.clone().clamp(0, 255).numpy()
    img = img.transpose(1, 2, 0).astype("uint8")
    img = Image.fromarray(img)
    img.save(filename)
```
- `data` is a tensor shaped `[channels, height, width]` (PyTorch convention) with values roughly in `[0,255]`.
- `.clamp(0, 255)`: clips out-of-range values (the network isn't forced to output exactly `[0,255]`, so this is a safety net).
- `.transpose(1, 2, 0)`: rearranges to `[height, width, channels]` — the convention PIL/numpy images use.
- `.astype("uint8")`: converts float pixel values to standard 8-bit image format.

```python
def gram_matrix(y):
    (b, ch, h, w) = y.size()
    features = y.view(b, ch, w * h)
    features_t = features.transpose(1, 2)
    gram = features.bmm(features_t) / (ch * h * w)
    return gram
```
This is **the** key mathematical trick of style transfer. Step by step, given a feature map of shape `[batch, channels, height, width]`:
- `y.view(b, ch, w*h)`: flatten each channel's 2D spatial grid into a 1D vector of length `h*w`. So now each of the `ch` channels is a "signal" of length `h*w`.
- `features.transpose(1,2)`: same data, transposed so we can matrix-multiply.
- `features.bmm(features_t)`: batch matrix multiply → for every pair of channels `(i, j)`, computes the dot product between channel `i`'s flattened signal and channel `j`'s flattened signal. Result shape: `[batch, ch, ch]` — a `ch x ch` matrix.
- **What this matrix means:** entry `(i,j)` = "how much do channel i and channel j activate together, across the whole image, regardless of *where* in the image?" High value = these two feature detectors tend to fire in the same places → that's a texture signature. This deliberately throws away spatial layout ("where is this pattern") and keeps only "what patterns co-occur" — which is why matching Gram matrices transfers *texture/style* rather than *content/layout*.
- `/ (ch*h*w)`: normalizes by size so the loss doesn't blow up for bigger feature maps.

```python
def normalize_batch(batch):
    mean = batch.new_tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
    std = batch.new_tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
    batch = batch.div_(255.0)
    return (batch - mean) / std
```
- This is a **separate** normalization from the ones above — this one is specifically for feeding images into **VGG16**, not `TransformerNet`.
- VGG16 was trained on ImageNet with images normalized by ImageNet's specific per-channel mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) — these are the well-known "ImageNet normalization constants" you'll see used anywhere a pretrained ImageNet model is involved.
- First divides by 255 (since input here is in `[0,255]` from `TransformerNet`'s world), then applies the ImageNet mean/std normalization VGG expects.
- So: `TransformerNet` operates in raw `[0,255]` pixel space, but right before anything touches VGG, it gets converted to VGG's expected input distribution. This conversion happens in `train.py` (see below) — never inside the model itself.

---

## 3. `train.py` — training loop, function by function

```python
def train(device, args):
    np.random.seed(0)
    torch.manual_seed(0)
```
- Fixed random seeds → reproducible training runs (same weight initialization, same data order every time you run it).

```python
    train_dataset = datasets.ImageFolder(args.dataset, transform=utils.train_transform(args.image_size))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=8)
```
- `ImageFolder` expects a directory of subfolders, each subfolder = one "class" (a leftover convention from classification datasets — here the class labels are simply ignored, since this is unsupervised; commonly people just dump all training photos, e.g. the COCO dataset, into one dummy subfolder).
- `num_workers=8`: 8 background processes load/preprocess images in parallel while the GPU trains — speeds up data loading.

```python
    transformer = TransformerNet().to(device)
    vgg = VGG16(requires_grad=False).to(device)

    optimizer = optim.Adam(transformer.parameters(), args.lr)
    l2_loss = torch.nn.MSELoss()
```
- Only `transformer`'s parameters go into the optimizer — `vgg` is never trained (consistent with `requires_grad=False` set inside `VGG16.__init__`).
- `l2_loss` (Mean Squared Error) is reused for **both** content loss and style loss — just applied to different things (raw features vs. Gram matrices).

```python
    style_transform = utils.style_transform()
    style = utils.load_image(args.style_image, size=args.style_size)
    style = style_transform(style)
    style = style.repeat(args.batch_size, 1, 1, 1).to(device)
```
- Loads the ONE style image (e.g. `mosaic.jpg`) for this whole training run — remember, this repo trains **one `TransformerNet` per style**, not a general "any style" model.
- `.repeat(args.batch_size, 1, 1, 1)`: duplicates the single style image `batch_size` times, so it can be compared against a full batch of content images at once, shape-for-shape.

```python
    features_style = vgg(utils.normalize_batch(style))
    gram_style = [utils.gram_matrix(y) for y in features_style]
```
- Runs the style image through VGG **once**, before the training loop even starts (since the style image never changes) — computes its Gram matrix at all 4 layers, and caches that (`gram_style`). This target never has to be recomputed each batch — a nice efficiency detail.

Now the actual training loop:

```python
    for epoch in range(args.epochs):
        transformer.train()
        metrics = {"content_loss": [], "style_loss": [], "total_loss": [], "count": 0}

        for i, (images, _) in enumerate(train_loader):
```
- `transformer.train()`: puts the network in training mode (relevant for things like Dropout/BatchNorm — here mainly affects `InstanceNorm2d`'s internal behavior).
- `(images, _)`: unpacks each batch — `images` is the batch of content photos; `_` throws away the class label from `ImageFolder` since it's unused.

```python
            metrics["count"] += images.size(0)
            optimizer.zero_grad()

            images = images.to(device)
            images_transformed = transformer(images)
```
- `zero_grad()`: clears gradients from the previous step (PyTorch accumulates gradients by default, so this is mandatory every iteration).
- `images_transformed = transformer(images)`: **this is the actual stylization** — the forward pass through the network being trained.

```python
            images = utils.normalize_batch(images)
            images_transformed = utils.normalize_batch(images_transformed)

            features = vgg(images)
            features_transformed = vgg(images_transformed)
```
- Both the original content photos AND the network's stylized output get normalized for VGG and run through it. Now we have VGG's "opinion" (feature activations) on both versions of the image.

```python
            content_loss = args.content_weight * l2_loss(features_transformed.relu2_2, features.relu2_2)
```
- Content loss: compares VGG's `relu2_2` features of the *stylized* output vs. the *original* photo. If they're similar, the stylized output still "looks like" the same photo content-wise (same objects/layout), even though the actual pixel colors/textures may be very different.
- Only ONE VGG layer (`relu2_2`) is used for content — a mid-depth layer, balancing "not too low-level (would force matching exact pixels/colors)" vs "not too high-level (would lose spatial detail)".

```python
            style_loss = 0.
            for ft_y, gm_s in zip(features_transformed, gram_style):
                gm_y = utils.gram_matrix(ft_y)
                style_loss += l2_loss(gm_y, gm_s[:images.size(0), :, :])
            style_loss *= args.style_weight
```
- Style loss: iterates over **all 4** VGG layers this time (`features_transformed` is the namedtuple with all 4, `gram_style` was precomputed for all 4 too).
- For each layer, compute the Gram matrix of the *stylized output*'s features, and compare it (MSE) to the *style image*'s precomputed Gram matrix at that same layer.
- `gm_s[:images.size(0), :, :]`: slices in case the last batch of an epoch is smaller than `batch_size` (so shapes match).
- Summed across all 4 layers → texture matching at multiple scales (low-level color/brushstroke patterns up through higher-level composition patterns).

```python
            total_loss = content_loss + style_loss
            total_loss.backward()
            optimizer.step()
```
- Combine both losses into one number, backpropagate through: total_loss → VGG (frozen, gradients pass through but don't update it) → `images_transformed` → **all the way back through `TransformerNet`**, updating only its weights.
- This is the entire "learning" step. Everything above it in the loop was just computing this one number and its gradient.

```python
            metrics["content_loss"].append(content_loss.item())
            ...
            if (i + 1) % args.log_interval == 0:
                msg = "..."
                print(msg)
```
- Just bookkeeping/logging — averages recent losses and prints progress every `log_interval` batches.

```python
    transformer.eval().cpu()
    filename = f"{os.path.splitext(os.path.basename(args.style_image))[0]}.pth"
    path = os.path.join(args.save_model, filename)
    torch.save(transformer.state_dict(), path)
```
- After all epochs finish: switch to eval mode, move to CPU (for portability), and save just this one style's trained weights — named after the style image file (e.g. `mosaic.jpg` → `mosaic.pth`). This is exactly why `weights/` has 4 separate `.onnx` files — 4 independent training runs, one per style.

`parse_args()` and `main()` (bottom of file) are standard `argparse` boilerplate + creating the output directory — nothing model-specific there.

---

## 4. `stylize.py` — using a trained model (3 modes)

```python
def content_image_preprocess(args):
    content_image = utils.load_image(args.content_image, scale=args.content_scale)
    content_image = utils.content_transform(content_image)
    content_image_tensor = content_image.unsqueeze(0)
    return content_image_tensor
```
- Shared by all 3 modes below. Loads your input photo, applies the same `[0,255]`-float transform used at training time (**important**: must match training preprocessing, or the network sees an unfamiliar input distribution), then `unsqueeze(0)` adds a batch dimension of 1 (network expects `[batch, C, H, W]`, a single image is `[C, H, W]`).

**Mode A — plain PyTorch inference (`stylize`):**
```python
def stylize(model, device, args):
    content_image_tensor = content_image_preprocess(args).to(device)
    model.to(device)
    model.eval()
    with torch.no_grad():
        output = model(content_image_tensor).cpu()
    utils.save_image(args.output_image, output[0])
```
- `model.eval()`: disables training-specific behavior.
- `torch.no_grad()`: don't track gradients — we're not training, this saves memory/compute.
- `output[0]`: strips the batch dimension (still just 1 image) before saving.

**Mode B — export to ONNX (`onnx_export`):**
```python
def onnx_export(model, device, args):
    content_image_tensor = content_image_preprocess(args).to(device)
    model.to(device); model.eval()
    torch.onnx.export(
        model, content_image_tensor, args.export_onnx,
        export_params=True,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=11
    )
```
- `torch.onnx.export` traces the model by literally running it once with `content_image_tensor` as example input, recording every operation, and saving that as a portable ONNX graph.
- `dynamic_axes`: without this, the exported model would be hardcoded to accept exactly the batch size (and possibly image size) used during export. This makes batch size flexible at inference time.
- This is how the pretrained `weights/*.onnx` files were most likely produced from `weights/*.pth`-style checkpoints trained by `train.py`.

**Mode C — run an already-exported ONNX model (`stylize_onnx`):**
```python
def stylize_onnx(device, args):
    assert not args.export_onnx
    import onnxruntime
    ort_session = onnxruntime.InferenceSession(
        args.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    content_image_tensor = content_image_preprocess(args).to(device)

    def to_numpy(tensor):
        return tensor.detach().cpu().numpy() if tensor.requires_grad else tensor.cpu().numpy()

    ort_inputs = {ort_session.get_inputs()[0].name: to_numpy(content_image_tensor)}
    ort_outs = ort_session.run(None, ort_inputs)
    img_out_y = ort_outs[0]

    output = torch.from_numpy(img_out_y)
    utils.save_image(args.output_image, output[0])
```
- No PyTorch model needed here at all — `onnxruntime` loads the `.onnx` file directly and runs it as an independent, optimized engine.
- `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`: tries GPU first, falls back to CPU if no CUDA GPU is available.
- Rest is the same idea as Mode A: preprocess, run, convert back to numpy → tensor → save.

```python
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model.endswith(".pth"):
        model = TransformerNet()
        model.load_state_dict(torch.load(args.model))
        if args.export_onnx:
            onnx_export(model, device, args)
        else:
            stylize(model, device, args)

    if args.model.endswith(".onnx"):
        stylize_onnx(device, args)
```
- Simple dispatcher based on file extension: `.pth` → load into PyTorch, either run directly or export to ONNX depending on whether `--export-onnx` was passed; `.onnx` → skip PyTorch entirely, run via `onnxruntime`.

---

## 5. `deploy/inference.py` — wraps ONNX inference for the web app

```python
class InferenceProcess:
    def __init__(self, model_path):
        self.ort_session = onnxruntime.InferenceSession(
            model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.model = TransformerNet()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
- Same ONNX-loading idea as `stylize_onnx`, packaged into a reusable class. Note `self.model = TransformerNet()` is created but **never actually used** in `__call__` below — dead code left over, likely from an earlier PyTorch-based version before they switched this deploy path to pure ONNX.

```python
    @staticmethod
    def _preprocess(image):
        transform = v2.Compose([
            v2.ToImage(),
            v2.Resize((1080, 1080)),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.0, 0.0, 0.0], std=[1/255.0, 1/255.0, 1/255.0])
        ])
        image_tensor = transform(image)
        return image_tensor.unsqueeze(0)
```
- Same `[0,255]`-float normalization trick as `utils.py`, plus a hardcoded resize to `1080x1080` for the web demo (fixed size, unlike `stylize.py` which preserves the original aspect ratio via `scale`).

```python
    def __call__(self, image):
        preprocessed_input = self._preprocess(image).to(self.device)
        ...
        ort_inputs = {self.ort_session.get_inputs()[0].name: to_numpy(preprocessed_input)}
        ort_outs = self.ort_session.run(None, ort_inputs)
        img_out_y = ort_outs[0]
        return torch.from_numpy(img_out_y)
```
- Makes the class **callable** (`instance(image)` works directly, thanks to `__call__`) — runs the ONNX model on the preprocessed image and returns the raw output tensor.

---

## 6. `deploy/app.py` — Flask web server

```python
MODEL_LIST = {
    "candy": "../weights/candy.onnx",
    "mosaic": "../weights/mosaic.onnx",
    "rain-princess": "../weights/rain-princess.onnx",
    "udnie": "../weights/udnie.onnx",
}
```
- Maps friendly names to the 4 pretrained style weight files.

```python
parser.add_argument("--model", type=str, default="mosaic", ...)
args = parser.parse_args()
```
- Which style to serve is chosen **once**, at server startup, via a command-line flag — not per-request. So one running server = one fixed style.

```python
@app.route('/')
def index():
    return render_template('index.html')
```
- Serves the upload page (the HTML file below).

```python
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})

    image = request.files['image']
    inference_instance = load_model(args.model)
    filename = image.name
    image = Image.open(image).convert('RGB')

    temp_dir = tempfile.gettempdir()
    image_path = os.path.join(temp_dir, f"{str(uuid.uuid4())}.jpg")

    with torch.no_grad():
        output = inference_instance(image)

    save_image(image_path, output[0])
    return jsonify({'output_image_path': image_path})
```
- Receives an uploaded image via HTTP POST.
- `load_model(args.model)` is called **on every single request** — this reloads the ONNX session from disk every time, which is wasteful (should be loaded once at startup instead and reused) but functionally works.
- Runs inference, saves the stylized result to a temp file with a random UUID name (avoids filename collisions between different users' requests), returns the file path as JSON.
- `filename = image.name` is computed but never actually used — more dead code.

```python
@app.route('/get_image/<image_name>')
def get_image(image_name):
    temp_dir = tempfile.gettempdir()
    image_path = os.path.join(temp_dir, image_name)
    return send_file(image_path, mimetype='image/png')
```
- Second endpoint the browser calls to actually fetch/display the resulting image file by name.

```python
app.run(port=args.port, debug=True)
```
- Starts the dev server. `debug=True` enables auto-reload and detailed error pages — fine for local testing, but should never be `True` in a real production deployment (it can expose a remote code execution console if the server is publicly accessible).

---

## 7. `deploy/templates/index.html` — the browser side

Plain HTML + vanilla JavaScript, no framework. Flow:
1. User picks a file → JS immediately shows a local preview of the **input** image using `URL.createObjectURL` (no server round-trip needed for this part).
2. User clicks "Predict" → JS builds a `FormData` with the file and `fetch()`-POSTs it to `/predict`.
3. Server responds with JSON containing the output image's temp file path.
4. JS extracts just the filename from that path and requests it from `/get_image/<name>`, then displays both input and output images side-by-side in a flex container.

---

## Summary: the full pipeline in one sentence per file

- **`model.py`** — defines *what* the two networks (`TransformerNet`, `VGG16`) look like.
- **`utils.py`** — defines *how* images get preprocessed and how style is mathematically measured (Gram matrix).
- **`train.py`** — the *learning* step: run photos through `TransformerNet`, judge the output with frozen `VGG16`, backpropagate into `TransformerNet` only, repeat for many epochs, save weights.
- **`stylize.py`** — the *using* step: load trained weights (PyTorch or ONNX), run one forward pass on a new photo, save result. Also converts `.pth` → `.onnx`.
- **`deploy/`** — packages the ONNX inference step behind a small Flask + HTML web UI so you can drag-and-drop a photo in a browser.

If you want, I can now do the same full line-by-line pass on the GAN or super-resolution project, or help you actually run/train this one on your machine.
