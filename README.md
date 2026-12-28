# ComfyUI Gradient Restoration

**Before (left) / After (right)**

<img width="2048" height="1114" alt="gradient-reference" src="https://github.com/user-attachments/assets/8eff95c3-21a2-4a69-8772-1c152fd4f838" />


Smooth out blotchy skies, uneven studio backdrops and flicker in AI video. **Gradient Restoration** works on decoded frames, so you can adjust the final look without sampling the video again. It runs on the CPU and needs no extra model weights.

## Workflow

![Get Image from Batch connected to Gradient Restoration and Video Combine](https://github.com/user-attachments/assets/ca6188e6-0d30-423b-ade5-386b14a8082a)

Place the node after **VAE Decode** and before **Video Combine**. If you already have a rendered clip, use the image output of a video loader instead. Route audio directly to Video Combine.

[Download the example workflow](./Gradient_Example.json) and open it in ComfyUI. This is the final processing chain only. Connect your decoded frames to **Get Image from Batch**, adjust the batch length (120 frames by default), and match the frame rate to your source. Enable `save_output` when you're ready to export. The example uses [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) for Video Combine.

## Installation

Run these commands from your ComfyUI directory, then restart ComfyUI.

~~~sh
cd custom_nodes
git clone https://github.com/Majeed-007/ComfyUI-Gradient-Restoration.git
~~~

Search for **Gradient Restoration - Digital Solutions** under **Digital Solutions / Video**. The node uses PyTorch, NumPy and OpenCV. If ComfyUI reports a missing `cv2` module, run `python -m pip install opencv-python-headless` in the environment that runs ComfyUI.

## Tuning a dark sky

Look at the darkest part of the sky first. Broad, cloudy patches are easiest to spot away from bright objects. Increase **radius** gradually if patches remain. Then check the glow along a bright rim and the fine branches of a tree against the sky. If those edges soften, raise **edge_protection** or reduce **strength**.

![Gradient Restoration controls with show_mask enabled](https://github.com/user-attachments/assets/fb41f24e-6b1a-4ecc-84aa-28e9b6110f3d)

Turn on **show_mask** to see where the correction applies. White areas receive the most smoothing. Black areas keep the original detail. **Turn it off before export.** For more control, connect a single MASK or one per frame. White allows correction and black protects the source.

| Control | Default | When to change it |
| --- | ---: | --- |
| strength | 0.98 | Lower it if subtle textures fade. Set to 0 to compare with the input. |
| radius | 52 | Adjust the smoothing scale in pixels to match the size of the patches. |
| edge_protection | 0.50 | Increase to preserve fine lines. Reduce if noise is being protected. |
| temporal | 0.65 | Blends similar areas across neighboring frames. Lower if motion leaves trails. Use 0 for unrelated images. |
| dither | 0.45 | Adds a fine, fixed pattern to reduce visible banding. Use 0 for a clean high-bit-depth intermediate. |
| show_mask | Off | Preview the correction mask in place of the video. |

## Testing and limits

On one 5-second MiniMax H3 clip (120 frames, 1600 × 896, 24 fps), we compared two exports from the same decoded frames. In the upper-left sky region, local brightness variation fell from 2.04 to 0.58 and average per-pixel brightness variation over time fell from 1.07 to 0.67. These measurements describe one crop. Check moving edges and fine textures in your own footage at full resolution.

The node processes RGB batches in order. Keep adjacent frames together and split at scene cuts. The float32 output alone uses about 2 GB of system RAM for the test clip, in addition to the input and working memory. Use shorter batches if needed.
