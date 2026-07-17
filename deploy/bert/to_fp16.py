import onnx
from onnxconverter_common import float16


# Load the ONNX model
model_path = "./deploy/bert/bert.onnx"
model = onnx.load(model_path)
model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
onnx.save(model_fp16, "./deploy/bert/bert_fp16.onnx")

# Check the data type of each tensor
def check_model_precision(model):
    for tensor in model.graph.initializer:
        if tensor.data_type == onnx.TensorProto.FLOAT:
            print(f"Tensor '{tensor.name}' is FP32.")
        elif tensor.data_type == onnx.TensorProto.FLOAT16:
            print(f"Tensor '{tensor.name}' is FP16.")
        else:
            print(f"Tensor '{tensor.name}' has an unsupported data type: {tensor.data_type}")

# Check model precision
check_model_precision(model_fp16)
