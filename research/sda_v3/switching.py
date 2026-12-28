"""Causal noise filter for the four noise levels of DiscardMemory."""
import numpy as np

if __package__:
    from .numerics import real_array
else:
    from numerics import real_array

# Fixed by the development search in switching_study.py.
HAZARDS = (0.002, 0.03, 1.0)


def transition(mass, evidence, rates):
    """Reweight the joint (reset rate, level) probabilities, then predict.

    The leading axes can index independent streams. The evidence is a vector
    over noise levels, shared by all rates. rates has shape (num_rates, 1).
    """
    weighted = mass * evidence[..., None, :]
    posterior = weighted / weighted.sum(axis=(-2, -1), keepdims=True)
    return ((1.0 - rates) * posterior
            + rates * posterior.sum(axis=-1, keepdims=True) / 4.0)


class SwitchingPrior:
    """Each hazard is a probability of redrawing a level uniformly per query.

    The reset rate is latent and fixed within a stream. A unit hazard represents
    level draws independent across queries. No target, time or changepoint input.
    """

    def __init__(self, hazards=HAZARDS):
        h = real_array(hazards)
        if (h.ndim != 1 or h.size == 0
                or np.any(h <= 0) or np.any(h > 1)):
            raise ValueError("Expected reset probabilities in (0,1]")
        self._rates = h.copy()[:, None]
        self._mass = np.empty((h.size, 4))
        self.reset()

    def reset(self):
        self._mass.fill(1.0 / self._mass.size)

    def prior(self):
        """Predict the next level using only already-observed queries."""
        return self._mass.sum(axis=0)

    def observe(self, log_evidence):
        e = real_array(log_evidence)
        if e.shape != (4,):
            raise ValueError("Expected four finite log evidence values")
        with np.errstate(under="ignore", over="ignore"):
            relative = np.exp(e - e.max())
            candidate = transition(self._mass, relative, self._rates)
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Unrepresentable noise posterior")
        self._mass = candidate
