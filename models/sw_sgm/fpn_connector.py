import torch
import torch.nn as nn

class FPN(nn.Module):
    def __init__ (self, out_channels=256):
        super(FPN, self).__init__()
        # The number of channels in the VGG19 feature maps at each level
        self.in_channels = [64, 128, 256, 512, 512]

        # 1x1 conv layers for lateral connections; makes the number of channels consistent across all levels
        self.lateral1 = nn.Conv2d(self.in_channels[0], out_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(self.in_channels[1], out_channels, kernel_size=1)
        self.lateral3 = nn.Conv2d(self.in_channels[2], out_channels, kernel_size=1)
        self.lateral4 = nn.Conv2d(self.in_channels[3], out_channels, kernel_size=1)
        self.lateral5 = nn.Conv2d(self.in_channels[4], out_channels, kernel_size=1)

        # 3x3 conv layers for output feature maps; helps to reduce aliasing effects from upsampling
        self.out1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.out2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.out3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.out4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.out5 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, vgg):
        # Unpack the VGG feature maps from main implementation
        c1, c2, c3, c4, c5 = vgg

        # Lateral connections
        l1 = self.lateral1(c1)
        l2 = self.lateral2(c2)
        l3 = self.lateral3(c3)
        l4 = self.lateral4(c4)
        l5 = self.lateral5(c5)

        # Top-down pathway
        p5 = l5
        p4 = l4 + nn.functional.interpolate(p5, size=l4.shape[-2:], mode='nearest')
        p3 = l3 + nn.functional.interpolate(p4, size=l3.shape[-2:], mode='nearest')
        p2 = l2 + nn.functional.interpolate(p3, size=l2.shape[-2:], mode='nearest')
        p1 = l1 + nn.functional.interpolate(p2, size=l1.shape[-2:], mode='nearest')

        # Output convolutions
        p1 = self.out1(p1)
        p2 = self.out2(p2)
        p3 = self.out3(p3)
        p4 = self.out4(p4)
        p5 = self.out5(p5)

        # Return an fpn object containing the feature maps at each level
        fpn = [p1, p2, p3, p4, p5]

        return fpn

        
        