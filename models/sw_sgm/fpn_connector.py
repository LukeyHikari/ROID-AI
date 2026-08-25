import torch.nn as nn


class FPN(nn.Module):
    """Feature Pyramid Network over the 5 VGG-19 stages.

    ``levels`` selects which pyramid levels are actually produced (1-indexed,
    ``p1``..``p5``). Only the convolutions those levels reach are built:

      - ``lateral_j`` is needed for every ``j >= min(levels)``, because the
        top-down pathway runs downward and level ``i`` is fed by everything
        above it: ``p4 = lateral4(c4) + up(lateral5(c5))``.
      - ``out_i`` is needed only for ``i`` in ``levels`` -- it is applied once,
        at the end, to that level alone, and is not part of the chain.

    Why this exists: a consumer of ``p4`` alone touches exactly ``lateral4``,
    ``lateral5`` and ``out4``. The other seven convolution pairs receive no
    gradient at any point and stay at their random initialisation for the whole
    of training, while still being saved into every checkpoint looking like
    trained weights -- and while still being *computed* and discarded on every
    forward pass. See ``docs/fpn_levels.md``.

    Two consumers, two configurations:

      - ``FPNRFR.fpn`` (flow path) -> ``levels=(4,)``
      - ``ROIDAI.feat_ext`` (synthesis) -> ``levels=(1, 2, 3, 4)``; it reads p1
        for the Stage 15 blend and p2/p3/p4 for GridNet, never p5, so ``out5``
        would be dead there too.

    ``forward`` always returns a 5-element list so existing indexing (``[3]``
    for p4) is unchanged; entries for levels not requested are ``None``.
    The default builds all five, which is what ``models/sw_sgm/sgm.py``'s
    inference path needs.
    """

    def __init__(self, out_channels=256, levels=(1, 2, 3, 4, 5)):
        super(FPN, self).__init__()
        # The number of channels in the VGG19 feature maps at each level
        self.in_channels = [64, 128, 256, 512, 512]

        levels = tuple(sorted(set(levels)))
        if not levels or levels[0] < 1 or levels[-1] > 5:
            raise ValueError(f"levels must be a non-empty subset of 1..5, got {levels}")
        self.levels = levels

        # Laterals: everything from the deepest level down to the shallowest
        # one requested, since the top-down chain passes through all of them.
        self.lateral_levels = tuple(range(levels[0], 6))

        # 1x1 conv layers for lateral connections; makes the number of channels consistent across all levels
        for j in self.lateral_levels:
            setattr(self, f'lateral{j}',
                    nn.Conv2d(self.in_channels[j - 1], out_channels, kernel_size=1))

        # 3x3 conv layers for output feature maps; helps to reduce aliasing effects from upsampling
        for i in levels:
            setattr(self, f'out{i}',
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))

    def forward(self, vgg):
        # Unpack the VGG feature maps from main implementation
        c = list(vgg)

        # Lateral connections (only those the requested levels reach)
        l = {j: getattr(self, f'lateral{j}')(c[j - 1]) for j in self.lateral_levels}

        # Top-down pathway, deepest first, stopping at the shallowest level
        # anything asked for. Uses pre-`out` values, matching the original.
        p = {}
        top = self.lateral_levels[0]
        for j in range(5, top - 1, -1):
            if j == 5:
                p[j] = l[j]
            else:
                p[j] = l[j] + nn.functional.interpolate(
                    p[j + 1], size=l[j].shape[-2:], mode='nearest')

        # Output convolutions, applied only to the requested levels
        out = [None] * 5
        for i in self.levels:
            out[i - 1] = getattr(self, f'out{i}')(p[i])

        # Return a 5-element list; unrequested levels are None
        return out
