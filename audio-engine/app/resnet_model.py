import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNet18Img(nn.Module):
    """ResNet18 model used by the final PCG bundle."""

    def __init__(self, pretrained=True, size=112):
        super().__init__()
        from torchvision.models import resnet18

        self.pretrained_loaded = False
        net = None
        if pretrained:
            try:
                from torchvision.models import ResNet18_Weights

                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                self.pretrained_loaded = True
            except Exception as exc:
                print(
                    "poids ImageNet indisponibles, entraînement depuis zéro :",
                    repr(exc)[:120],
                )
        if net is None:
            net = resnet18(weights=None)
        net.fc = nn.Linear(512, 2)
        self.net = net
        self.size = size
        self.cam_layer = net.layer4[-1]

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        if self.size != x.shape[-1]:
            x = F.interpolate(
                x,
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
            )
        return self.net(x)
