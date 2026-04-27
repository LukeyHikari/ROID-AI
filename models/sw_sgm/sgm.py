from shared_vgg import createSharedVGG19
from fpn_connector import FPN

if __name__ == "__main__":
    # Load 2 Gengas
    input_frame_0 = 1
    input_frame_1 = 2


    # Create the shared VGG19 model
    shared_vgg19 = createSharedVGG19()

    # Create the FPN connector
    fpn = FPN(out_channels=256)

    # Extract features from the Gengas and create the FPN feature maps
    feat0 = shared_vgg19(input_frame_0)
    feat1 = shared_vgg19(input_frame_1)
    fpn0 = fpn(feat0)
    fpn1 = fpn(feat1)
