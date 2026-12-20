# Kandinsky 6 Lite Distill Dev

This isolated inventory is not a supported MovieMaker model yet. It is not wired into normal MovieMaker and does not run inference.

- Model: [official Lite Distill checkpoint](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers/tree/4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81), 32 runtime files, 26,670,691,331 bytes. Documentation and sample media are not part of the runtime payload.
- Offline inspection: `python tools/kandinsky6_dev/model_store.py` prints the manifest; add a local snapshot directory to check size and recorded digest without downloading or changing anything.
- Dev download window: `python -m tools.kandinsky6_dev.download_window --cache <model-folder>`. It shows the pinned revision, folder and maximum size before any transfer.
- Next milestone: verify native Windows/NVIDIA text and image runs, original-image conditioning, both MP4 tracks, and the existing editor before publishing. See #27.
