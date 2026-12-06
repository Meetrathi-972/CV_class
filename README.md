# CLIP Person Retrieval and TensorRT Experiments

Course project on text-to-image person retrieval with CLIP embeddings. The project explored supervised training, ONNX export, and TensorRT inference on ICFG-PEDES. The CPU example evaluates labeled embeddings without downloading data or weights.

## Run the metrics demo

```sh
python -m pip install -r requirements.txt
python retrieval_metrics.py
python retrieval_metrics.py embeddings.npz
```

The synthetic demo should report 1.0 for each metric. For your own data, supply queries and gallery as two-dimensional NumPy arrays with the same embedding dimension, plus query_ids and gallery_ids as numeric or string labels. Recall@K measures whether each text query retrieves a matching image in its first K results. mAP averages precision across every relevant gallery item per query. Queries with no relevant gallery item score zero.

## Experiment files

| File | Purpose |
| --- | --- |
| [retrieval_metrics.py](retrieval_metrics.py) | Standalone CPU implementation of text-to-image retrieval metrics |
| [export_onnx.py](export_onnx.py) | Export a compatible TorchScript image encoder with a 224 x 224 input |
| [experiments/clip_training.py](experiments/clip_training.py) | Historical PyTorch and Transformers training experiment |
| [experiments/tensorrt_inference.py](experiments/tensorrt_inference.py) | Historical GPU inference and throughput experiment |

To export, install PyTorch and ONNX and run python export_onnx.py encoder.pt --output encoder.onnx. The historical experiments require independently obtained ICFG-PEDES data and compatible weights. The TensorRT script also needs a matching NVIDIA driver, TensorRT runtime, PyCUDA, PyTorch, torchvision, Pillow, pandas, tqdm, and OpenAI CLIP. Run the GPU experiment from the repository root with `python -m experiments.tensorrt_inference ENGINE DATASET_DIR CAPTIONS_CSV`, with image_path, description, and id columns in the CSV. TensorRT engines depend on the GPU and runtime that built them. The GPU and training paths are preserved as experiments and have not been reproduced in this release.

To start the historical training experiment, run `python experiments/clip_training.py CAPTIONS_CSV IMAGE_ROOT` after installing PyTorch, torchvision, Transformers, Pillow, pandas, tqdm, and scikit-learn.
