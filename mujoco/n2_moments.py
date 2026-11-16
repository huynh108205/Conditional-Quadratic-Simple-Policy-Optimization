"""Conditional ratio moments for hard-clipped diagonal Gaussians.

Reference inputs are frozen. Moment arithmetic is float64, retaining gradients
to new-policy inputs. No caps, floors, variance projection or dropped samples.
Population and raw-gradient identities require the stated advantage/dependence
and integrability assumptions; they are not empirical-batch/Adam guarantees.
"""
from dataclasses import dataclass
import math
import torch


class MomentDomainError(FloatingPointError):
    pass


@dataclass(frozen=True)
class Reference:
    mu: torch.Tensor
    std: torch.Tensor
    latent: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    interior: torch.Tensor
    log_measure: torch.Tensor

    def subset(self, indices):
        return Reference(**{name: getattr(self, name)[indices] for name in self.__dataclass_fields__})


def _finite(*values):
    if not all(bool(torch.isfinite(value).all()) for value in values):
        raise FloatingPointError('Nonfinite N2 input or intermediate')


def prepare_reference(mu, std, latent, lower, upper):
    if mu.shape != std.shape or mu.shape != latent.shape or mu.ndim != 2:
        raise ValueError('Matching [sample, coordinate] inputs required')
    if any(x.requires_grad for x in (mu, std, latent)):
        raise ValueError('Old reference and sampled latent must be detached')
    if any(x.dtype not in (torch.float32, torch.float64) for x in (mu, std, latent)):
        raise TypeError('float32 or float64 inputs required')
    if not (mu.device == std.device == latent.device):
        raise ValueError('Input device mismatch')
    mu, std, latent = (x.to(torch.float64) for x in (mu, std, latent))
    lo = torch.as_tensor(lower, dtype=mu.dtype, device=mu.device).detach().expand_as(mu)
    hi = torch.as_tensor(upper, dtype=mu.dtype, device=mu.device).detach().expand_as(mu)
    _finite(mu, std, latent, lo, hi)
    if not bool(((std > 0) & (lo < hi)).all()):
        raise ValueError('Positive std and finite ordered bounds required')
    left, right = latent <= lo, latent >= hi
    interior = ~(left | right)
    log_measure = torch.empty_like(mu)
    if bool(interior.any()):
        z = (latent[interior]-mu[interior])/std[interior]
        log_measure[interior] = -.5*z.square()-std[interior].log()-.5*math.log(2*math.pi)
    if bool(left.any()):
        log_measure[left] = torch.special.log_ndtr((lo[left]-mu[left])/std[left])
    if bool(right.any()):
        log_measure[right] = torch.special.log_ndtr((mu[right]-hi[right])/std[right])
    _finite(log_measure)
    return Reference(mu, std, latent, lo, hi, left, right, interior, log_measure)


def log_moments(mu, std, reference):
    if mu.shape != reference.mu.shape or std.shape != mu.shape:
        raise ValueError('New policy/reference shape mismatch')
    if mu.device != reference.mu.device or std.device != mu.device:
        raise ValueError('New policy/reference device mismatch')
    mu, std = mu.to(torch.float64), std.to(torch.float64)
    _finite(mu, std)
    if not bool((std > 0).all()):
        raise ValueError('New std must be positive')
    lm1, lm2 = torch.empty_like(mu), torch.empty_like(mu)
    inside = reference.interior
    if bool(inside.any()):
        z = (reference.latent[inside]-mu[inside])/std[inside]
        lp = -.5*z.square()-std[inside].log()-.5*math.log(2*math.pi)
        lm1[inside] = lp-reference.log_measure[inside]
        lm2[inside] = 2*lm1[inside]
    for mask, bound, direction in [(reference.left, reference.lower, 1.),
                                   (reference.right, reference.upper, -1.)]:
        if not bool(mask.any()):
            continue
        old_mu, old_std = reference.mu[mask], reference.std[mask]
        delta = (mu[mask]-old_mu)/old_std
        v = std[mask]/old_std
        remaining = 2-v.square()
        if not bool((remaining > 0).all()):
            raise MomentDomainError('Infinite/unsupported Gaussian tail second moment; no clamp')
        cutoff = (bound[mask]-old_mu)/old_std
        lm1[mask] = torch.special.log_ndtr(direction*(cutoff-delta)/v)-reference.log_measure[mask]
        # Dimensionless completion of the square avoids large absolute mu terms.
        log_k = delta.square()/remaining-v.log()-.5*remaining.log()
        tilted_mean = 2*delta/remaining
        tilted_arg = direction*(cutoff-tilted_mean)*remaining.sqrt()/v
        lm2[mask] = log_k+torch.special.log_ndtr(tilted_arg)-reference.log_measure[mask]
    result = lm1.sum(-1), lm2.sum(-1)
    _finite(*result)
    return result


def objective(mu, std, reference, advantages, epsilon=.2):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Positive finite epsilon required')
    if advantages.shape != (mu.shape[0],) or advantages.requires_grad:
        raise ValueError('Frozen per-sample advantage required')
    _finite(advantages)
    log1, log2 = log_moments(mu, std, reference)
    # E[(r-1)^2] = (E[r]-1)^2 + Var(r). expm1 protects the
    # near-reference differences; tiny negative variance due to float64
    # rounding is observed, never silently clamped to zero.
    gap = log2-2*log1
    if bool((gap < -1e-9).any()):
        raise FloatingPointError('Conditional moment Jensen inequality failed beyond roundoff tolerance')
    mean = log1.exp()
    variance = (2*log1).exp()*torch.expm1(gap)
    penalty = torch.expm1(log1).square()+variance
    value = advantages*mean-advantages.abs()*penalty/(2*epsilon)
    _finite(mean, variance, penalty, value)
    if not bool((mean > 0).all()):
        raise FloatingPointError('Unrepresentable ratio; no floor')
    return value


def domain_diagnostics(std, reference):
    with torch.no_grad():
        ratio2 = (std.detach().double()/reference.std).square()
        return dict(max_variance_ratio=float(ratio2.max()),
                    second_moment_domain_violations=int((ratio2 >= 2).sum()),
                    sufficient_fourth_moment_domain_violations=int((ratio2 >= 4/3).sum()),
                    note='Sufficient Gaussian domains only; bounded advantage and fixed-policy assumptions also required')
