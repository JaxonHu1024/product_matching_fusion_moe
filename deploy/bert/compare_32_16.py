import time
import onnxruntime as ort
import numpy as np


ori_session = ort.InferenceSession("./deploy/bert/bert.onnx", providers=["CUDAExecutionProvider"])
input_name = ori_session.get_inputs()[0].name
output_names = [output.name for output in ori_session.get_outputs()]
input = {input_name:np.random.rand(1,3,224,224).astype(np.float32)}

infer_num = 100

time_begin = time.time()
for i in range(infer_num):
    output_ori = ori_session.run(output_names,input)
time_end = time.time()
print("Ori Resnet50 spend time : %.4fms"%((time_end - time_begin)*1000 /infer_num))


fp16_session = ort.InferenceSession("./deploy/bert/bert_fp16.onnx", providers=["CUDAExecutionProvider"])
time_begin = time.time()
for i in range(infer_num):
    output_fp16 = fp16_session.run(output_names,input)
time_end = time.time()
print("Fp16 Resnet50 spend time : %.4fms"%((time_end - time_begin)*1000/infer_num))

def compute_mse(predict, target):
    return np.mean((predict - target) ** 2)

print(output_fp16[0][0])
print(output_ori[0][0])
mse = compute_mse(output_fp16[0][0], output_ori[0][0])
print("MSE : %.6f"%mse)