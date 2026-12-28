"""Causal noise filter for the four noise levels of DiscardMemory."""
import numpy as np

if __package__:
    from .numerics import real_array
else:
    from numerics import real_array

# Fixed by the development search in switching_study.py.
HAZARDS = (0.002, 0.03, 1.0)


def log_transition(log_mass, log_evidence, rates):
    """Update joint log probabilities for one observation per stream.

    Keep the posterior mass of *each reset rate* in log space. Normalizing
    likelihoods alone loses unlikely rates permanently on long streams.
    Leading dimensions index independent streams. rates has shape (H, 1).
    """
    with np.errstate(under="ignore", over="ignore", divide="ignore"):
        relative = log_evidence - log_evidence.max(axis=-1, keepdims=True)
        joint = log_mass + relative[..., None, :]
        per_rate = np.logaddexp.reduce(joint, axis=-1, keepdims=True)
        normalizer = np.logaddexp.reduce(per_rate, axis=-2, keepdims=True)
        # A unit hazard has no persistence term (log(0) = -infinity).
        keep = np.log1p(-rates) + joint
        redraw = np.log(rates) - np.log(4.) + per_rate
        return np.logaddexp(keep, redraw) - normalizer


def level_prior(log_mass):
    """Project to the four observable levels without rounding the stored state."""
    with np.errstate(under="ignore"):
        return np.exp(np.logaddexp.reduce(log_mass, axis=-2))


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
        self._log_mass = np.empty((h.size, 4))
        self.reset()

    def reset(self):
        self._log_mass.fill(-np.log(self._log_mass.size))

    @property
    def _mass(self):
        """Diagnostic probability view. Never use rounded entries for updates."""
        with np.errstate(under="ignore"):
            return np.exp(self._log_mass)

    def prior(self):
        """Predict the next level using only already-observed queries."""
        return level_prior(self._log_mass)

    def observe(self, log_evidence):
        e = real_array(log_evidence)
        if e.shape != (4,):
            raise ValueError("Expected four finite log evidence values")
        candidate = log_transition(self._log_mass, e, self._rates)
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Unrepresentable noise posterior")
        self._log_mass = candidate
