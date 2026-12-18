"""V3 keeps the V2 spectrum/structure towers and changes the training objective."""
from __future__ import annotations
import importlib.util,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('class2_dual_encoder_v2_parent',ROOT/'experiments/class2_dual_encoder_pubchem_v2/model.py')
_mod=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=_mod;_spec.loader.exec_module(_mod)
DualEncoderV2=_mod.DualEncoderV2
class DualEncoderV3(DualEncoderV2):
    """Same parameterization as V2; V3 behavior is in its contrastive loss."""
    def encode_spectrum_v3(self,inputs):
        return self.encode_spectrum_v2(inputs)
