import os
from transformers import BertTokenizer
from models.correlation_model.med import BertConfig, BertModel
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.storage import load_checkpoint

BERT_DIR = os.environ.get("BERT_BASE_DIR", "./ckpt/bert-base-uncased")
TEXT_CKPT = "./ckpt/multimodal_text_encoder.pth"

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
print("loading state dict for text_encoder...Bert_Pretrain")
state_dict = load_checkpoint(TEXT_CKPT, map_location="cpu")
state_dict = state_dict['model']
new_state_dict = {k.replace('Qformer.bert','text_encoder'): v for k,v in state_dict.items()}
missing, unexpected = model.load_state_dict(new_state_dict,strict=False)
print(f'missing keys: {missing}')
model.eval()

caption = 'convert bert model to onnx for fast deploy'
inputs = tokenizer(caption, padding='longest', truncation=True, max_length=80,
                        return_tensors="pt").to(next(model.text_proj.parameters()).device)
input_ids = inputs['input_ids']
attention_mask = inputs['attention_mask']
print(input_ids)
print(attention_mask)
feat = model(input_ids,attention_mask)
print(feat.shape)


# ONNX output path
onnx_model_path = "./deploy/bert/bert.onnx"

# Dynamic axes to support variable batch size and sequence length
dynamic_axes = {
    'input_ids': {0: 'batch_size', 1: 'sequence_length'},
    'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
    'output': {0: 'batch_size', 1: 'sequence_length'}
}

# Export the model
torch.onnx.export(
    model,                            # model to convert
    (input_ids, attention_mask),      # model inputs
    onnx_model_path,                  # output file
    opset_version=11,                 # ONNX opset version
    do_constant_folding=True,         # enable constant folding
    input_names=['input_ids', 'attention_mask'],    # input names
    output_names=['output'],                        # output names
    dynamic_axes=dynamic_axes                       # dynamic axes
)

print(f"model exported to {onnx_model_path}")
