import os
from transformers import BertTokenizer
from models.correlation_model.med import BertConfig, BertModel
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import onnx
import onnxruntime as ort
import numpy as np

BERT_DIR = os.environ.get("BERT_BASE_DIR", "./ckpt/bert-base-uncased")
tokenizer = BertTokenizer.from_pretrained(BERT_DIR, local_files_only=True)
tokenizer.add_special_tokens({'bos_token':'[DEC]'})
print('load BertTokenizer success!')

encoder_config = BertConfig.from_json_file(os.path.join(BERT_DIR, 'bert_config.json'))
print('load bert_config.json success!')

encoder_config.encoder_width = 768

class OnnxModel(nn.Module):
    def __init__(self):
        # Bert Init
        super().__init__()
        # Bert initialization
        self.text_encoder = BertModel.from_pretrained(
            BERT_DIR,
            config=encoder_config,
            add_pooling_layer=False,
            local_files_only=True,
        )
        self.text_encoder.resize_token_embeddings(len(tokenizer))

        text_width = self.text_encoder.config.hidden_size
        self.text_proj = nn.Linear(text_width, 256)


    def forward(self, input_ids, attention_mask):
        text_output = self.text_encoder(input_ids, attention_mask = attention_mask,
                                        return_dict = True, mode = 'text')
        text_feat = F.normalize(self.text_proj(text_output.last_hidden_state[:,0,:]),dim=-1)

        return text_feat




model = OnnxModel()
model.eval()

caption = ['convert bert model to onnx for fast deploy']*10
inputs = tokenizer(caption, padding='longest', truncation=True, max_length=80,
                        return_tensors="pt").to(next(model.text_proj.parameters()).device)
input_ids = inputs['input_ids']
attention_mask = inputs['attention_mask']
ort_inputs = {
    'input_ids': input_ids.numpy(),
    'attention_mask': attention_mask.numpy()
}

ort_session = ort.InferenceSession('./deploy/bert/bert.onnx')
ort_session16 = ort.InferenceSession('./deploy/bert/bert_fp16.onnx')


def benchmark_pytorch(model, input_ids, attention_mask, iterations=100):
    model.eval()
    with torch.no_grad():
        # warmup
        for _ in range(10):
            model(input_ids, attention_mask)
        start_time = time.time()
        for _ in range(iterations):
            model(input_ids, attention_mask)
        end_time = time.time()
    avg_time = (end_time - start_time) / iterations
    return avg_time

pytorch_time = benchmark_pytorch(model, input_ids, attention_mask)
print(f"PyTorch model avg inference time: {pytorch_time * 1000:.3f} ms")

def benchmark_onnxruntime(ort_session, input, iterations=100):
    ort_inputs = input
    # warmup
    for _ in range(10):
        ort_session.run(None, ort_inputs)
    start_time = time.time()
    for _ in range(iterations):
        ort_session.run(None, ort_inputs)
    end_time = time.time()
    avg_time = (end_time - start_time) / iterations
    return avg_time

onnx_time = benchmark_onnxruntime(ort_session, ort_inputs)
print(f"ONNX model avg inference time: {onnx_time * 1000:.3f} ms")

onnx_time16 = benchmark_onnxruntime(ort_session16, ort_inputs)
print(f"ONNX fp16 model avg inference time: {onnx_time16 * 1000:.3f} ms")
