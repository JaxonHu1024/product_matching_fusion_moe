import os
from pathlib import Path
from transformers import BertTokenizer
from .med import BertConfig, BertModel
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.storage import load_checkpoint

# Local directory holding the BERT base weights + config.
DEFAULT_BERT_DIR = os.environ.get("BERT_BASE_DIR", "./ckpt/bert-base-uncased")
# Local path or ``hf://<repo_id>/<file>`` URI for the fine-tuned text encoder.
DEFAULT_TEXT_CKPT = os.environ.get(
    "TEXT_ENCODER_CKPT",
    "./ckpt/multimodal_text_encoder.pth",
)


class Bert_Pretrain(nn.Module):
    def __init__(self, bert_dir=DEFAULT_BERT_DIR):
        # Bert Init
        super().__init__()
        bert_path = Path(bert_dir).expanduser()
        if not bert_path.is_dir():
            raise FileNotFoundError(
                "BERT_BASE_DIR must point to a local directory containing "
                "the tokenizer, bert_config.json, and model weights"
            )
        bert_path = bert_path.resolve()

        self.tokenizer = BertTokenizer.from_pretrained(
            str(bert_path),
            local_files_only=True,
        )
        self.tokenizer.add_special_tokens({'bos_token':'[DEC]'})
        print('load BertTokenizer success!')

        # Bert config
        encoder_config = BertConfig.from_json_file(
            os.path.join(bert_path, 'bert_config.json')
        )
        print('load bert_config.json success!')

        encoder_config.encoder_width = 768

        # Bert initialization
        self.text_encoder = BertModel.from_pretrained(
            str(bert_path),
            config=encoder_config,
            add_pooling_layer=False,
            local_files_only=True,
        )
        self.text_encoder.resize_token_embeddings(len(self.tokenizer))

        #self.fusion_proj = nn.Linear(768, 512)
        text_width = self.text_encoder.config.hidden_size
        self.text_proj = nn.Linear(text_width, 256)


    def forward(self, caption):
        # text
        text = self.tokenizer(caption, padding='longest', truncation=True, max_length=80,
                                return_tensors="pt").to(next(self.text_proj.parameters()).device)
        text_output = self.text_encoder(text.input_ids, attention_mask = text.attention_mask,
                                        return_dict = True, mode = 'text')
        text_feat = F.normalize(self.text_proj(text_output.last_hidden_state[:,0,:]),dim=-1)

        return text_feat

def init_text_encoder(ckpt_path=DEFAULT_TEXT_CKPT):
    model = Bert_Pretrain()
    print("loading state dict for text_encoder...Bert_Pretrain")
    state_dict = load_checkpoint(ckpt_path, map_location="cpu")
    state_dict = state_dict['model']
    new_state_dict = {k.replace('Qformer.bert','text_encoder'): v for k,v in state_dict.items()}
    missing, unexpected = model.load_state_dict(new_state_dict,strict=False)
    print(f'missing keys: {missing}')
    return model

if __name__ == '__main__':
    model = init_text_encoder()
    x = ['hello', 'world']
    y = model(x)
    print(y.shape)
