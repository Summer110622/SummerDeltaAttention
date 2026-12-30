"""Optional device-resident PyTorch implementation of the SafeSDA decode cache.

Requires the existing trainable extra. Inference only; no autograd history,
model downloads, model patching, or new dependency in the NumPy package.
"""
from __future__ import annotations

from copy import copy

from functools import wraps

import torch
import torch.nn.functional as F

from .safe import _integer, _scalar


def _no_autocast(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        # All actual computation uses the declared FP32 intermediates, even
        # when the surrounding model has CPU/CUDA autocast enabled.
        tensor = next((x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)), None)
        if tensor is not None and tensor.device.type in ("cpu", "cuda"):
            with torch.autocast(device_type=tensor.device.type, enabled=False):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)
    return wrapped


def _tensor(x, name, device=None, shape=None):
    if (not isinstance(x, torch.Tensor) or not x.is_floating_point()
            or (device is not None and x.device != device)
            or (shape is not None and x.shape != shape)):
        raise ValueError(f"invalid {name} tensor, shape, or device")
    y = x.detach().float()
    # A generous finite bound prevents FP32 products/norms overflowing on
    # adversarial inputs. Ordinary projected activations are far smaller.
    if not bool(torch.isfinite(y).all()) or (y.numel() and bool(y.abs().max() > 1e12)):
        raise ValueError(f"{name} must be finite and at most 1e12 in magnitude")
    return y


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-12)


@torch.no_grad()
@_no_autocast
def causal_attention_mass_torch(keys, queries, *, scale=None, observation_window=16):
    """Device-resident equivalent of causal_attention_mass (FP32 arithmetic)."""
    k = _tensor(keys, "keys")
    q = _tensor(queries, "queries", k.device)
    if k.ndim != 3 or q.ndim != 3:
        raise ValueError("keys and queries must be rank-three tensors")
    g,n,d = k.shape
    h,m,dq = q.shape
    if min(g,d,h) < 1 or h % g or dq != d or not 1 <= m <= n:
        raise ValueError("invalid prefix/GQA dimensions")
    w = min(m, _integer("observation_window", observation_window, 1))
    s = d**-0.5 if scale is None else _scalar("scale", scale, 0, 1e12, strict=True)
    z = (q[:, -w:].reshape(g,h//g,w,d) @ k[:,None].transpose(-1,-2))*s
    if not bool(torch.isfinite(z).all()):
        raise FloatingPointError("nonfinite attention scores")
    mask = torch.arange(n,device=k.device)[None,:] <= torch.arange(n-w,n,device=k.device)[:,None]
    return z.masked_fill(~mask, -torch.inf).softmax(-1).sum((1,2))


class SafeSDATorch:
    """Device-native single-stream, grouped-query post-prefill SafeSDA.

    Inputs and outputs have the same layout as the NumPy API. FP16, BF16 and
    FP32 storage are supported, FP32 is used for the read and delta state.
    The output is cast to the input query dtype. The fixed arrays are on
    the input device. Call under the model's inference/no-grad context.
    """

    @torch.no_grad()
    @_no_autocast
    def __init__(self, keys, values, queries, *, budget_bytes, recent_window=64,
                 observation_window=16, beta=.2, ridge=32., mix=.1,
                 relative_clip=.1, scale=None, storage_dtype=None,
                 delta_enabled=True, archive_capacity=None, gate="fixed"):
        k = _tensor(keys,"keys")
        v = _tensor(values,"values",k.device)
        q = _tensor(queries,"queries",k.device)
        if k.ndim != 3 or v.ndim != 3 or q.ndim != 3:
            raise ValueError("prefix keys, values and queries must be rank three")
        g,n,d = k.shape
        dv = v.shape[-1]
        h,m,dq = q.shape
        if min(g,d,dv,h) < 1 or v.shape[:2] != (g,n) or h % g or dq != d or not (1 <= m <= n if n else m == 0):
            raise ValueError("invalid prefix/GQA dimensions")
        self.groups,self.heads,self.key_dim,self.value_dim = g,h,d,dv
        self.device = k.device
        if not isinstance(gate, str) or gate not in ("fixed", "adaptive"):
            raise ValueError("gate must be 'adaptive' or 'fixed'")
        self.gate = gate
        self.budget_bytes = _integer("budget_bytes",budget_bytes,1)
        recent_window = _integer("recent_window",recent_window,1)
        observation_window = _integer("observation_window",observation_window,1)
        self.beta = _scalar("beta",beta,0,2)
        self.ridge = _scalar("ridge",ridge,1e-12,1e12)
        self.mix = _scalar("mix",mix,0,.1)
        self.relative_clip = _scalar("relative_clip",relative_clip,0,.1)
        self.scale = d**-.5 if scale is None else _scalar("scale",scale,0,1e12,strict=True)
        if not isinstance(delta_enabled,bool):
            raise ValueError("delta_enabled must be boolean")
        self.delta_enabled = delta_enabled
        self.storage_dtype = keys.dtype if storage_dtype is None else storage_dtype
        if self.storage_dtype not in (torch.float16,torch.bfloat16,torch.float32):
            raise ValueError("storage_dtype must be float16, bfloat16 or float32")
        record_bytes = (d+dv)*torch.empty((),dtype=self.storage_dtype).element_size()
        matrix_bytes = d*dv*4 if delta_enabled else 0
        maxcap = (self.budget_bytes-matrix_bytes)//record_bytes
        self.capacity = maxcap if archive_capacity is None else _integer("archive_capacity",archive_capacity,1)
        if not 1 <= self.capacity <= maxcap:
            raise ValueError("budget cannot hold requested archive plus delta state")
        k,v = self._packed(k),self._packed(v)
        self._keys = torch.zeros((g,self.capacity,d),device=self.device,dtype=self.storage_dtype)
        self._values = torch.zeros((g,self.capacity,dv),device=self.device,dtype=self.storage_dtype)
        self._state = torch.zeros((g,d,dv),device=self.device,dtype=torch.float32) if delta_enabled else None
        w = min(recent_window,self.capacity-1,n)
        self._older = min(self.capacity-1-w,n-w)
        self._recent = w
        self.discarded_count = n - self.retained_count
        if n:
            mass = causal_attention_mass_torch(k,q,scale=self.scale,observation_window=observation_window)
            for j in range(g):
                old = torch.argsort(mass[j,:n-w],descending=True,stable=True)[:self._older].sort().values
                keep = torch.cat((old,torch.arange(n-w,n,device=self.device)))
                self._keys[j,:len(keep)] = k[j,keep]
                self._values[j,:len(keep)] = v[j,keep]
                if delta_enabled:
                    rejected = torch.ones(n,device=self.device,dtype=torch.bool)
                    rejected[keep] = False
                    for t in torch.where(rejected)[0]:
                        self._state[j] = self._updated(self._state[j],k[j,t],v[j,t])

    @classmethod
    def from_prefix(cls, keys, values, queries, **kwargs):
        return cls(keys, values, queries, **kwargs)

    def _packed(self,x):
        if x.numel() and bool(x.abs().max() > torch.finfo(self.storage_dtype).max):
            raise ValueError("KV exceeds storage dtype range")
        return x.to(self.storage_dtype)

    def _updated(self,s,k,v):
        u = _unit(k.float())
        updated = s+self.beta*u[:,None]*(v.float()-u@s)[None,:]
        if not bool(torch.isfinite(updated).all()):
            raise FloatingPointError("nonfinite delta state")
        return updated

    @property
    def payload_bytes(self):
        arrays = (self._keys,self._values) if self._state is None else (self._keys,self._values,self._state)
        return sum(x.numel()*x.element_size() for x in arrays)

    @property
    def payload_bytes_per_head(self):
        return self.payload_bytes//self.groups

    @property
    def retained_count(self):
        return self._older+self._recent

    def archive(self):
        return self._keys[:,:self.retained_count].clone(),self._values[:,:self.retained_count].clone()

    def delta_state(self):
        return None if self._state is None else self._state.clone()

    @torch.no_grad()
    @_no_autocast
    def read(self, query, *, details=False):
        q = _tensor(query,"query",self.device,(self.heads,self.key_dim))
        if not self.retained_count:
            a = torch.zeros((self.heads,self.value_dim),device=self.device,dtype=torch.float32)
            info = {"base":a.clone(),"correction":a.clone(),"gate":a[:,0].clone(),"fallback":torch.zeros(self.heads,device=self.device,dtype=torch.bool)}
            out = a.to(query.dtype)
            return (out,info) if details else out
        x = self._keys[:,:self.retained_count].float()
        y = self._values[:,:self.retained_count].float()
        q = q.reshape(self.groups,self.heads//self.groups,self.key_dim)
        score = (q@x.transpose(-1,-2))*self.scale
        if not bool(torch.isfinite(score).all()):
            raise FloatingPointError("nonfinite attention scores")
        weights = score.softmax(-1)
        a = weights @ y
        gate = torch.zeros_like(a[..., 0])
        c = torch.zeros_like(a)
        fallback = torch.zeros(a.shape[:2],device=self.device,dtype=torch.bool)
        if self.discarded_count and self.delta_enabled and self.mix and self.relative_clip:
            gate.fill_(1.)
            if self.gate == "adaptive":
                pressure = min(1., self.discarded_count / self.retained_count)
                gate = pressure * (1. - weights.amax(dim=-1))
            u = _unit(x)
            ut = u.transpose(-1,-2)
            r, status = torch.linalg.solve_ex(ut@u+self.ridge*torch.eye(self.key_dim,device=self.device,dtype=torch.float32),
                                             ut@y+self.ridge*self._state)
            trial = self.mix*(_unit(q)@r-a)
            norm = trial.norm(dim=-1,keepdim=True)
            limit = self.relative_clip*a.norm(dim=-1,keepdim=True)
            # A failed solve or nonfinite result uses the exact archive output.
            valid = (status==0)[:,None] & torch.isfinite(trial).all(-1) & torch.isfinite(norm[...,0])
            c = torch.where(valid[...,None],trial*torch.minimum(torch.ones_like(limit),limit/norm.clamp_min(1e-12)),c)
            fallback = ~valid
            c = gate[..., None] * c
        a,c = a.reshape(self.heads,self.value_dim),c.reshape(self.heads,self.value_dim)
        result = (a+c).to(query.dtype)
        # Rounding to a low-precision query dtype can overflow near its limit;
        # use the base in such a head rather than returning an invalid tensor.
        bad = ~torch.isfinite(result).all(-1)
        if bool(bad.any()):
            result = torch.where(bad[:,None],a.to(query.dtype),result)
            c = torch.where(bad[:,None],torch.zeros_like(c),c)
            fallback = fallback.reshape(self.heads) | bad
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("archive output exceeds query dtype range")
        fallback = fallback.reshape(self.heads)
        gate = gate.reshape(self.heads).masked_fill(fallback, 0.)
        info = {"base":a,"correction":c,"gate":gate,"fallback":fallback}
        return (result,info) if details else result

    @torch.no_grad()
    @_no_autocast
    def step(self,query,key,value,*,details=False):
        _tensor(query,"query",self.device,(self.heads,self.key_dim))
        k = self._packed(_tensor(key,"key",self.device,(self.groups,self.key_dim)))
        v = self._packed(_tensor(value,"value",self.device,(self.groups,self.value_dim)))
        # Stage the append and any eviction until the output cast succeeds.
        candidate = copy(self)
        candidate._keys = self._keys.clone()
        candidate._values = self._values.clone()
        end = self.retained_count
        if end == self.capacity:
            candidate.discarded_count += 1
            if self.delta_enabled:
                candidate._state = torch.stack([
                    self._updated(self._state[g], self._keys[g, self._older],
                                  self._values[g, self._older])
                    for g in range(self.groups)
                ])
            candidate._keys[:, self._older:end-1] = self._keys[:, self._older+1:end]
            candidate._values[:, self._older:end-1] = self._values[:, self._older+1:end]
            end -= 1
        else:
            candidate._recent += 1
        candidate._keys[:, end] = k
        candidate._values[:, end] = v
        result = candidate.read(query, details=details)
        self._keys, self._values, self._state = candidate._keys, candidate._values, candidate._state
        self._recent = candidate._recent
        self.discarded_count = candidate.discarded_count
        return result
