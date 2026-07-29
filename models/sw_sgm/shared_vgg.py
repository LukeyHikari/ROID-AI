import torch.nn as nn
import torchvision.models as models

def createSharedVGG19():
    sharedVgg19 = SharedVgg19(layers=[2, 7, 12, 21, 30], requires_grad=False)
    sharedVgg19.eval() # Set to evaluation mode since we're using pretrained weights and not training the VGG19
    return sharedVgg19

# USAGE: model = SharedVgg19(layers=[2, 7, 12, 21, 30], requires_grad=False)
class SharedVgg19(nn.Module):
    def __init__(self, layers, requires_grad=False):
        super(SharedVgg19, self).__init__()
        from torchvision import models

        # Load the pretrained VGG19 model and extract its features
        vgg_pretrained_features = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features

        # Store the selected layers for later use
        self.selected_layers = layers

        # Get slices of the VGG19 features based on the specified layers
        self.slice1 = nn.Sequential(*list(vgg_pretrained_features)[:layers[0]]) # relu 1_1
        self.slice2 = nn.Sequential(*list(vgg_pretrained_features)[layers[0]:layers[1]]) # relu 1_2
        self.slice3 = nn.Sequential(*list(vgg_pretrained_features)[layers[1]:layers[2]]) # relu 2_2
        self.slice4 = nn.Sequential(*list(vgg_pretrained_features)[layers[2]:layers[3]]) # relu 3_4
        self.slice5 = nn.Sequential(*list(vgg_pretrained_features)[layers[3]:layers[4]]) # relu 4_4

        # Freeze weights if needed
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x):
        # Pass the input through the slices and collect the outputs
        relu_1 = self.slice1(x)
        relu_2 = self.slice2(relu_1)
        relu_3 = self.slice3(relu_2)
        relu_4 = self.slice4(relu_3)
        relu_5 = self.slice5(relu_4)
        out = [relu_1, relu_2, relu_3, relu_4, relu_5]
        return out