import argparse
import torch
import os

def convert_to_onnx(model_path, output_path="vit.onnx"):
    # Load TorchScript model
    model = torch.jit.load(model_path)
    model.eval()

    # Dummy input for tracing
    dummy_input = torch.randn(1, 3, 224, 224)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )

    print(f"Model has been successfully converted to ONNX format and saved as {output_path}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a TorchScript model to ONNX format.")
    parser.add_argument("model_path", type=str, help="Path to the TorchScript .pt model file")
    parser.add_argument("--output", type=str, default="vit.onnx", help="Output ONNX filename (default: vit.onnx)")

    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"Error: The file '{args.model_path}' does not exist.")
    else:
        convert_to_onnx(args.model_path, args.output)
