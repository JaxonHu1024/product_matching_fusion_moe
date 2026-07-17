import os
from transformers import BertTokenizer
from models.correlation_model.pretrain_text import init_text_encoder
import torch
import torch.nn as nn
import torch.nn.functional as F

import onnx
import onnxruntime as ort
import numpy as np
import time

BERT_DIR = os.environ.get("BERT_BASE_DIR", "./ckpt/bert-base-uncased")
tokenizer = BertTokenizer.from_pretrained(BERT_DIR, local_files_only=True)
tokenizer.add_special_tokens({'bos_token':'[DEC]'})
print('load BertTokenizer success!')

model = init_text_encoder()

# Load the ONNX model
onnx_model = onnx.load('./deploy/bert/bert.onnx')
onnx.checker.check_model(onnx_model)
print("ONNX model check passed")

# Create an ONNX Runtime session
ort_session = ort.InferenceSession('./deploy/bert/bert.onnx')

caption = 'convert bert model to onnx for fast deploy'
inputs = tokenizer(caption, padding='longest', truncation=True, max_length=80,
                        return_tensors="pt").to(next(model.text_proj.parameters()).device)
input_ids = inputs['input_ids']
attention_mask = inputs['attention_mask']

# Prepare inputs
ort_inputs = {
    'input_ids': input_ids.numpy(),
    'attention_mask': attention_mask.numpy()
}

# Run inference
t1 = time.time()
ort_outs = ort_session.run(['output'], ort_inputs)
t2 = time.time()

# Get the PyTorch model output
with torch.no_grad():
    t3 = time.time()
    torch_out = model(caption).numpy()
    t4 = time.time()
# Compare results
np.testing.assert_allclose(torch_out, ort_outs[0], rtol=1e-06, atol=1e-06)
print("ONNX output matches the original model")
print(torch_out.shape)
print(t2-t1)
print('------------------------------')
print(ort_outs)
norm = ort_outs[0][0].astype(np.float16).tolist()
print(norm)
print(t4-t3)


