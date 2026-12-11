import torch.nn as nn
import math
import torch.utils.model_zoo as model_zoo
from models.vit.vit import *
from models.fusion import *
def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, last=False):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride
        self.last = last

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual

        out = self.relu(out)

        return out

class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=10, args=None):
        self.inplanes = 16
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 16, layers[0])
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2, last_phase=True)
#         self.avgpool = nn.AvgPool2d(8, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.fc = nn.Linear(64 * block.expansion, num_classes, bias=False)
        self.args = args
        if not args.use_vit and not getattr(args, 'use_vit_only', False):
            self.fc = nn.Linear(64 * block.expansion, num_classes, bias=False)
        elif getattr(args, 'use_vit_only', False):
            # ViT-only single stream (ablation for Comment 6)
            self.vit = ViT(patch_size=args.patch_size, dim=args.vit_dim, depth=6, heads=8, mlp_dim=128)
            self.fc = nn.Linear(args.vit_dim, num_classes, bias=False)
        else:
            self.vit = ViT(patch_size=args.patch_size, dim=args.vit_dim, depth=6, heads=8, mlp_dim=128)
            if getattr(args, 'fusion_type', None) == 'weighted':
                self.feature_fusion = FeatureFusion()
                self.use_weighted = True
                self.fc = nn.Linear(64 * block.expansion, num_classes, bias=False)
            else:
                # default: cross attention (matches all existing cifar checkpoints)
                self.cross_attention = SimpleCrossAttention(cnn_dim=64, vit_dim=args.vit_dim, emb_dim=args.fusion_dim, num_heads=8)
                self.use_weighted = False
                self.fc = nn.Linear(args.fusion_dim, num_classes, bias=False)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1, last_phase=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        if last_phase:
            for i in range(1, blocks-1):
                layers.append(block(self.inplanes, planes))
            layers.append(block(self.inplanes, planes, last=True))
        else:
            for i in range(1, blocks):
                layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def cnn_forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x

    # vit extrator
    def vit_forward(self, x):
        x = self.vit(x)
        return x
        
    def forward(self, x):
        if getattr(self.args, 'use_vit_only', False):
            vit_feature = self.vit(x)
            features_moco = self.fc(vit_feature)
            return vit_feature, features_moco
        cnn_feature = self.cnn_forward(x)
        if not self.args.use_vit:
            feature_moco = self.fc(cnn_feature)
            return cnn_feature, feature_moco
        vit_feature = self.vit(x)
        if getattr(self, 'use_weighted', False):
            feature = self.feature_fusion(cnn_feature, vit_feature)
        else:
            feature = self.cross_attention(cnn_feature, vit_feature)
        features_moco = self.fc(feature)
        return feature, features_moco

def resnet20(**kwargs):
    n = 3
    model = ResNet(BasicBlock, [n, n, n], **kwargs)
    return model
