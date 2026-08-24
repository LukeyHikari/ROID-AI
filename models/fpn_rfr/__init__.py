# models/fpn_rfr/ — FPN Recurrent Flow Refinement (Stage 9).
#
# corr.py, update.py, utils.py and LICENSE are vendored verbatim from
# AnimeInterp (models/rfr_model/).  fpn_rfr.py is the refactor: FPN features in
# place of the BasicEncoder feature extractor, plus the ROI texture map
# concatenated into the coarse-flow initialization.
#
# extractor.py is deliberately NOT vendored — it is bypassed in its entirety.

from .fpn_rfr import FPNRFR, ErrorAttention, backwarp, roi_to_tensor

__all__ = ['FPNRFR', 'ErrorAttention', 'backwarp', 'roi_to_tensor']
