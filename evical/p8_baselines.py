"""Release version of p8_baselines (protocol P8).

In the project archive this module also holds our ports of Cardigan (Caceres & Paccanaro, PLoS Comput Biol 2019;
code licensed CC BY-NC 4.0) and IDLP (Zhang et al., BMC Bioinformatics 2018; code without a licence). The ports are
not redistributed. Supplementary Section S5 of the paper describes every change, so that they can be rebuilt from the
authors' code: https://paccanarolab.org/cardigan and https://github.com/nkiip/IDLP.

EviCal's diffusion features (ecpx.py) need only five helpers. consistency_diffusion.py re-implements them from the
published methods with bit-for-bit identical results, so ecpx.py runs unchanged. The popularity tie-break below is this
project's own code. Asking for a Cardigan or IDLP function raises an AttributeError that says so.
"""
import numpy as np

from .consistency_diffusion import (cardigan_labels, consistency_S, device_of,  # noqa: F401
                                    disease_similarity, ppi_matrix)

TIE = 1e-9

_PORTS = {"CARDIGAN_DEFAULT", "IDLP_DEFAULT", "sigmoid_scale", "CardiganDiffusion", "cardigan_scores", "prince_init",
          "disisolate", "idlp_core", "idlp_inputs", "idlp_scores"}


def popularity_tie(B):
    """Tie-break of the non-neural methods: 1e-9 times each gene's number of training diseases."""
    return TIE * np.asarray(B.Y_train().sum(0)).ravel()


def __getattr__(name):
    if name in _PORTS:
        raise AttributeError(f"p8_baselines.{name} belongs to the Cardigan or IDLP port, which is not part of the "
                             "code release (see the docstring of evical/p8_baselines.py)")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
