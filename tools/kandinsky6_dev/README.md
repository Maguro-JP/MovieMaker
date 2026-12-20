# Kandinsky 6 Lite Distill Dev

This is an isolated Dev adapter, not a supported MovieMaker model. It is not wired into normal MovieMaker and has not generated a video with official weights.

- Model: [official Lite Distill checkpoint](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers/tree/4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81), 32 runtime files, 26,670,691,331 bytes. Documentation and sample media are not part of the runtime payload.
- Offline inspection: `python tools/kandinsky6_dev/model_store.py` prints the manifest; add a local snapshot directory to check size and recorded digest without downloading or changing anything.
- Dev download window: `python -m tools.kandinsky6_dev.download_window --cache <model-folder>`. It shows the pinned revision, folder and maximum size before any transfer.
- Worker integration: `load_pipeline(cache=...)` checks the fixed snapshot, CUDA and native BF16, and requests local Safetensors from [Diffusers 0.43.0](https://github.com/huggingface/diffusers/tree/v0.43.0). Component offload needs Accelerate. The checkpoint metadata declares a patched Diffusers build; the constructor slots match, but released-runtime compatibility, dependency versions outside Diffusers, and VRAM/host RAM have not been verified. A worker must terminate on cancellation during a blocking load. Do not call this from the UI thread.
- Next milestone: verify native Windows/NVIDIA text and image runs, original-image conditioning, both MP4 tracks, and the existing editor before publishing. See #27.
