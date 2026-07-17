import torch
import torch.nn as nn
import tensorflow as tf
import numpy as np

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

pt_model = DNN(1538,[768, 384, 96, 1], dropout=0.2)
print('load pt model')
ckpt = load_checkpoint('./ckpt/fusion_mlp.pth', map_location="cpu")
state_dict = {k.replace('fusion_head.',''): v for k,v in ckpt.items() if k.startswith("fusion_head")}
msg = pt_model.load_state_dict(state_dict, strict=True)
pt_model.eval()
print(msg)

print('load tf model')
# Load the converted TensorFlow model
tf_model = tf.saved_model.load("./deploy/mlp/mlp_deploy_tf")

# Get the inference function (usually 'serving_default')
infer = tf_model.signatures["serving_default"]
check = []
for i in range(100):
    input = torch.randn(1, 1538)


    with torch.no_grad():
        pt_out = pt_model(input).numpy()[0][0]

    input_data = tf.constant(input.numpy(), dtype=tf.float32)  # replace with real input
    tf_out = infer(input=input_data)['output'].numpy()[0][0]
    diff = np.isclose(pt_out, tf_out, rtol=1e-04, atol=1e-06)

    print(f'pt: {pt_out} tf: {tf_out} is_equal: {diff}')
    check.append(diff)
print('----------------------------------------')
print(f'all equal? {all(check)}')

