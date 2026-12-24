# SPDX-License-Identifier: MPL-2.0
import numpy as np
from PIL import Image
import torch
import torchvision as tv
m=tv.models.resnet18()
m.load_state_dict(torch.load('/vision/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
m.eval()
x=tv.models.ResNet18_Weights.DEFAULT.transforms()(Image.open('/vision/dog.jpg').convert('RGB')).unsqueeze(0)
np.save('/net/input.npy',x.numpy())
torch.onnx.export(m,x,'/net/resnet18.onnx',input_names=['input'],opset_version=17,do_constant_folding=True)
print("exported",m(x).argmax().item())
