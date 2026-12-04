import torch
import torch.nn as nn
import copy

@torch.no_grad()
def compute_conceptor(feats, aperture=4):
    D = feats.size(1)
    I = torch.eye(D, device=feats.device, dtype=feats.dtype)
    R = (feats.T @ feats) / feats.size(0)
    C = R @ torch.linalg.inv(R + (aperture ** -2) * I)
    return C


@torch.no_grad()
def compute_known_subspace(feats, aperture=4):
    return compute_conceptor(feats, aperture=aperture)


@torch.no_grad()
def compute_known_energy_ratio(z, known_subspace, eps=1e-12):
    sub = known_subspace.to(dtype=z.dtype, device=z.device)
    proj = z @ sub
    num = (z * proj).sum(dim=-1)
    den = (z * z).sum(dim=-1).clamp_min(eps)
    return (num / den).clamp(0.0, 1.0)

class RASA:

    def __init__(self, model, aga_weight=1.0):
        self.model = model
        self.aga_weight = aga_weight

        self.known_subspace = None
        self.adaptive_projection_weight = None
        self._ref_features = None
        self._labeled_mask = None
        self._aga_active = False
        self._aga_scale = 1.0

        self._hook_handle = None
        self._install_hook()

    def _install_hook(self):
        def _make_hook(coordinator):
            def _hook(grad):
                if coordinator.known_subspace is None:
                    return grad
                g = grad.clone()
                if coordinator.adaptive_projection_weight is not None:
                    w = coordinator.adaptive_projection_weight.to(
                        dtype=g.dtype, device=g.device)
                    sub = coordinator.known_subspace.to(
                        dtype=g.dtype, device=g.device)
                    proj = g @ sub
                    g = g - w.unsqueeze(1) * proj
                if coordinator._aga_active and coordinator._ref_features is not None:
                    delta = coordinator._ref_features.to(
                        dtype=g.dtype, device=g.device)
                    mask = coordinator._labeled_mask.to(
                        dtype=g.dtype, device=g.device).unsqueeze(1)
                    scale = coordinator._aga_scale / max(
                        mask.sum().item() * g.size(1), 1.0)
                    g = g + scale * mask * delta
                return g
            return _hook

        def _fwd_hook(module, input, output):
            if isinstance(output, torch.Tensor) and output.requires_grad:
                output.register_hook(_make_hook(self))

        self._hook_handle = self.model.register_forward_hook(_fwd_hook)

    def set_conceptor(self, C):
        self.known_subspace = C.detach()

    def set_projection_weight(self, adaptive_projection_weight):
        self.adaptive_projection_weight = adaptive_projection_weight.detach()

    def set_aga_alignment(self, labeled_mask, reference_features):
        self._aga_active = False
        if reference_features is None or labeled_mask is None:
            return
        if labeled_mask.sum().item() <= 0:
            return
        self._ref_features = reference_features.detach()
        self._labeled_mask = labeled_mask.detach()
        self._aga_scale = float(self.aga_weight)
        self._aga_active = True

    def close(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

def create_reference_model(model):
    ref = copy.deepcopy(model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    return ref


@torch.no_grad()
def build_known_subspace_from_loader(model, labeled_loader, device, aperture=4):
    model.eval()
    feats = []
    for batch in labeled_loader:
        input_ids = batch[0].to(device)
        attn_mask = batch[1].to(device)
        e1_pos = batch[3].to(device)
        e2_pos = batch[4].to(device)
        _, emb = model(input_ids, attention_mask=attn_mask,
                       e1_pos=e1_pos, e2_pos=e2_pos)
        feats.append(emb.cpu())
    if len(feats) == 0:
        return None
    Z = torch.cat(feats, dim=0)
    D = Z.size(1)
    if Z.size(0) < D:
        return torch.eye(D) * 0.1
    known_sub = compute_known_subspace(Z.to(device), aperture=aperture)
    return known_sub


@torch.no_grad()
def compute_reference_energy_mu(ref_model, labeled_loader, known_subspace, device):
    ref_model.eval()
    vals = []
    for batch in labeled_loader:
        input_ids = batch[0].to(device)
        attn_mask = batch[1].to(device)
        e1_pos = batch[3].to(device)
        e2_pos = batch[4].to(device)
        _, emb = ref_model(input_ids, attention_mask=attn_mask,
                           e1_pos=e1_pos, e2_pos=e2_pos)
        e = compute_known_energy_ratio(emb, known_subspace)
        vals.append(e)
    if len(vals) == 0:
        return 0.5
    return torch.cat(vals).mean().item()
