import torch
import torch.nn as nn

from utils.storage import load_checkpoint


class DNN(nn.Module):
    def __init__(self, input_dim, hidden_units, activation=nn.GELU(), dropout=0.2, flag_last_norm=False):
        super(DNN, self).__init__()
        self.layers = nn.ModuleList()
        self.flag_last_norm = flag_last_norm
        self.activation = activation
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i, hidden_unit in enumerate(hidden_units):
            self.layers.append(nn.Linear(input_dim, hidden_unit))
            input_dim = hidden_unit
            if (i + 1) < len(hidden_units) or flag_last_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_unit))
            else:
                self.batch_norms.append(None)
            if dropout:
                self.dropouts.append(nn.Dropout(dropout))
            else:
                self.dropouts.append(None)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = self.activation(x)
            if self.batch_norms[i]:
                x = self.batch_norms[i](x)
            if self.dropouts[i]:
                x = self.dropouts[i](x)
        return x

model = DNN(1538,[768, 384, 96, 1], dropout=0.2)
ckpt = load_checkpoint('./ckpt/fusion_mlp.pth', map_location="cpu")
state_dict = {k.replace('fusion_head.',''): v for k,v in ckpt.items() if k.startswith("fusion_head")}
msg = model.load_state_dict(state_dict, strict=True)
model.eval()
print(msg)
dummy_input = torch.randn(1, 1538)  # adjust to match your model input shape

torch.onnx.export(
    model,
    dummy_input,
    "./deploy/mlp/mlp_deploy.onnx",
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    },
    opset_version=11  # adjust opset version as needed
)
