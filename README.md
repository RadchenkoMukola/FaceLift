# 3D Face Reconstruction from a Single 2D Image (FaceLift)

The whole pipeline, from environment setup to the result screenshots, is in the Colab notebook [`facelift_3d_face_reconstruction.ipynb`](facelift_3d_face_reconstruction.ipynb) in this repository. To reproduce the results, open it in Google Colab, switch to a T4 GPU runtime (*Runtime → Change runtime type*), upload `frontal.jpg` and `profile.jpg`, and run the cells from top to bottom. The sections below explain what the notebook does and what I found.

## 1. Selected Method and Rationale
This project uses **FaceLift** (original repository: https://github.com/weijielyu/FaceLift). I chose FaceLift because it generates a full 360-degree 3D Gaussian head representation from a single portrait, including hair, ears, and the back of the head, and downloads its pretrained weights directly from HuggingFace without requiring external FLAME license registration.

## 2. Environment, Dependencies, and Code Changes
* **Environment:** Google Colab (Cloud), Tesla T4 GPU (15 GB VRAM). Colab's default Python is too new for FaceLift, so the notebook builds a separate Python 3.10 environment with `micromamba` and runs FaceLift inside it.
* **Software Versions:** Python 3.10.22 (via `micromamba`), PyTorch 2.4.0+cu124, CUDA Toolkit 12.4, Diffusers 0.30.3, Transformers 4.44.2, xFormers 0.0.27.post2, `diff-gaussian-rasterization`, `facenet-pytorch`, `rembg`, `onnxruntime`, `rich`.
* **External Assets:** Pretrained weights (`wlyu/OpenFaceLift`, `imagenet-vgg-verydeep-19.mat`, and `u2net.onnx`) download automatically on the first run of `inference.py` and are excluded from this repository via `.gitignore`.
* **Changes to Original Code:** the notebook applies both changes automatically (in its "Patch FaceLift for the T4" and environment-build cells), so the original FaceLift code does not need to be edited by hand.
  1. In `gslrm/model/utils_transformer.py` (lines 174, 181, and 189), replaced `op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp)` with `op=None`. This allows xFormers to use its `cutlassF` kernel on Turing GPUs (Tesla T4, compute capability 7.5) instead of requiring Ampere (>8.0).
  2. Added `#include <cstdint>` to `cuda_rasterizer/rasterizer_impl.h` and compiled `diff-gaussian-rasterization` with `g++-12` and `TORCH_CUDA_ARCH_LIST="7.5"` for Ubuntu 24.04 compatibility.

## 3. Input Preparation and Commands
Two photographs (`frontal.jpg` and `profile.jpg`) were captured in the same session against a neutral background at the same camera distance, slightly below eye level, with a neutral expression and closed mouth. Original photos were kept untouched for ORTUS submission. Before running inference, the notebook applies the EXIF orientation tags (`ImageOps.exif_transpose`) and saves PNG copies in `prepared_inputs/`.

The notebook runs FaceLift's `inference.py` through a small helper function (`run_facelift`) inside the Python 3.10 environment. The equivalent commands are:

~~~bash
# Frontal image (automatic MTCNN cropping + 3D reconstruction)
python inference.py --input_dir inputs_frontal --output_dir outputs_frontal

# Profile image (the default run triggers the MTCNN fallback error)
python inference.py --input_dir inputs_profile_auto --output_dir outputs_profile_auto
~~~

Outputs are saved per input folder as `input.png`, `multiview.png`, `output.png`, `turntable.mp4`, and `gaussians.ply`. The notebook also displays them and saves four turntable frames (front, three-quarter, side, opposite side) as the screenshots shown below.

## 4. Results and Analysis

### Frontal Reconstruction
![Frontal Turnaround Views](frontal_turntable_views.png)
![Frontal Multi-view Grid](frontal_multiview_render.png)

* **Preserved features:** From the frontal input, the model preserved overall facial proportions, eye and eyebrow spacing, nose width, mustache, beard texture, and hair volume across the front and three-quarter views.
* **Observed defects and causes:** Because `frontal.jpg` was captured slightly from below eye level, the predicted jawline and beard tilt slightly upward in the side profile. Fine edges around the beard and neck appear slightly soft due to the 512x512 input size and background removal (`rembg`).
* **Predicted (unobserved) regions:** The back of the head, the ears, the side silhouette of the nose and chin, and the depth of the beard were not visible in `frontal.jpg` and were completely predicted by the diffusion model.

### Profile Input Failure and Investigation
The notebook's "Experiment: what about the profile photo?" section runs both attempts described below.

![Profile Manual Fallback Views](profile_manual_failure_views.png)

* **Automatic detection failure:** Running `inference.py` on `profile.jpg` failed during preprocessing with `Failed to process profile.png: No face detected in the image, applying fallback processing`. FaceLift's fallback branch then saved a 4-channel RGBA image instead of a 3-channel RGB image on a white background, crashing the VAE with `RuntimeError: expected input[6, 4, 512, 512] to have 3 channels, but got 4 channels instead`.
* **Manual crop test:** `inference.py` defines `--auto_crop` with `action="store_true", default=True`, so auto-cropping cannot be disabled via the command line. The notebook works around this by wrapping the script and setting `auto_crop=False` after the arguments are parsed (`run_facelift(..., auto_crop=False)`). With a manually square-cropped 512x512 RGB profile, the pipeline finished, but it produced a distorted head with a second hallucinated face on the opposite side. This happens because FaceLift's multi-view diffusion model assumes the input image is always a 0-degree frontal face, so a 90-degree profile violates its expected input pose.

### Plausibility vs. Geometric Accuracy
Although the frontal turnaround renders look realistic, smooth multi-view rendering does not prove true physical dimensions. A single 2D image lacks metric depth scale, and comparing the frontal model's predicted side view against the actual `profile.jpg` shows differences in nose angle and beard profile. A concrete way to check true geometric accuracy would be to capture a calibrated stereo pair (or a 3D LiDAR/depth scan) from the side and compare measured physical distances, such as nose-to-ear or chin-to-forehead height, against the scaled 3D output.
