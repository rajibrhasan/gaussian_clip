import torch
import torch.nn.functional as F

def lunif(x,t=2):
    sq_pdist = torch.pdist(x.float(),p=2).pow(2)
    return sq_pdist.mul(-t).exp().mean().log()

def rel_lalign_torch(x,y,alpha=2):
    pos_align = (x-y).norm(dim=1).pow(alpha)
    
    diff_tensor = (x.unsqueeze(1) - y.unsqueeze(0)).view(x.shape[0], x.shape[0], x.shape[1])  # N*N*D element-wise diff
    diff_tensor = diff_tensor.norm(dim=2).pow(alpha)
    diff_tensor.fill_diagonal_(10000.0)
    # comp with top 1 neg
    neg_align = diff_tensor.min(dim=1).values
    relalign = (pos_align - neg_align).mean()

    return relalign


def compute_mean_cov(z: torch.Tensor, eps=1e-4):
    """
    Compute mean and covariance of raw embeddings.
    z: [B, D]
    """
    B, D = z.shape
    mu = z.mean(dim=0, keepdim=True)          # [1, D]
    zc = z - mu                               # centered
    cov = (zc.T @ zc) / max(1, B - 1)         # unbiased cov
    cov = cov + eps * torch.eye(D, device=z.device)  # regularization
    return mu.squeeze(0), cov



def matrix_sqrt_and_invsqrt(cov: torch.Tensor, eps=1e-6):
    """
    Compute covariance^{1/2} and covariance^{-1/2} via eigen decomposition.
    """
    eigvals, eigvecs = torch.linalg.eigh(cov)     # symmetric cov → eigh
    eigvals = torch.clamp(eigvals, min=eps)       # numerical stability

    D_sqrt  = torch.diag(torch.sqrt(eigvals))
    D_isqrt = torch.diag(1.0 / torch.sqrt(eigvals))

    cov_sqrt  = eigvecs @ D_sqrt  @ eigvecs.T
    cov_isqrt = eigvecs @ D_isqrt @ eigvecs.T

    return cov_sqrt, cov_isqrt

def gaussian_align(z, mu_src, cov_src, mu_tgt, cov_tgt):
    """
    Perform multivariate Gaussian alignment:
    1) Whitening (source)
    2) Coloring (target)
    """
    # whiten source
    _, cov_src_isqrt = matrix_sqrt_and_invsqrt(cov_src)

    # color to target
    cov_tgt_sqrt, _ = matrix_sqrt_and_invsqrt(cov_tgt)

    z_white = (z - mu_src) @ cov_src_isqrt
    z_tgt   = z_white @ cov_tgt_sqrt + mu_tgt

    return z_tgt

def gaussianity_loss(mu: torch.Tensor, cov: torch.Tensor):
    """
    Encourages embeddings to follow N(0, I).
    """
    D = cov.size(0)
    I = torch.eye(D, device=cov.device)

    mean_term = (mu ** 2).sum() / D
    cov_term  = torch.norm(cov - I, p="fro") ** 2 / (D * D)

    return mean_term + cov_term




def contrastive_infonce(a, b, temperature=0.07):
    logits = (a @ b.t()) / temperature
    labels = torch.arange(a.size(0), device=a.device)
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_ab + loss_ba)

def cross_entropy(preds, targets, reduction='none'):
    log_softmax = torch.nn.LogSoftmax(dim=-1)
    loss = (-targets * log_softmax(preds)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()
    
def clip_loss(logits,targets):
    img_loss = cross_entropy(logits,targets)
    txt_loss = cross_entropy(logits.T,targets.T)
    final_loss = ((img_loss + txt_loss)/2.0 ).mean()
    return final_loss


def clip_gauss_ga_loss(
    img_emb,
    txt_emb,
    lambda_g=0.01,
    lambda_TI=0.5,
    lambda_IT=0.5,
    temperature=0.07,
):
    # ---------- CLIP loss ----------
    zI = F.normalize(img_emb, dim=-1)
    zT = F.normalize(txt_emb, dim=-1)
    L_clip = contrastive_infonce(zI, zT, temperature)

    # ---------- Gaussian losses ----------
    mu_I, cov_I = compute_mean_cov(img_emb)
    mu_T, cov_T = compute_mean_cov(txt_emb)

    L_gauss_I = gaussianity_loss(mu_I, cov_I)
    L_gauss_T = gaussianity_loss(mu_T, cov_T)

    # ---------- GA transforms ----------
    covI_sqrt, covI_inv = matrix_sqrt_and_invsqrt(cov_I)
    covT_sqrt, covT_inv = matrix_sqrt_and_invsqrt(cov_T)

    zT_w = (txt_emb - mu_T) @ covT_inv.T
    zT_to_I = F.normalize(zT_w @ covI_sqrt.T + mu_I, dim=-1)

    zI_w = (img_emb - mu_I) @ covI_inv.T
    zI_to_T = F.normalize(zI_w @ covT_sqrt.T + mu_T, dim=-1)

    L_TI = contrastive_infonce(zT_to_I, zI, temperature)
    L_IT = contrastive_infonce(zI_to_T, zT, temperature)

    # ---------- Total ----------
    total_loss = (
        L_clip +
        lambda_g * (L_gauss_I + L_gauss_T) +
        lambda_TI * L_TI +
        lambda_IT * L_IT
    )

    logs = {
        "total": total_loss.detach().item(),
        "clip": L_clip.detach().item(),
        "gauss_I": L_gauss_I.detach().item(),
        "gauss_T": L_gauss_T.detach().item(),
        "TI": L_TI.detach().item(),
        "IT": L_IT.detach().item(),
    }

    return total_loss, logs
