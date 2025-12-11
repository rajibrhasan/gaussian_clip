import torch
import os
import random
import numpy as np

def compute_metrics_pytorch(logits):
    sorted_logits = torch.sort(-logits, dim=1).values
    pos_logits = torch.diag(-logits)
    pos_logits = pos_logits.unsqueeze(1)
    idx = sorted_logits - pos_logits
    idx = torch.where(idx == 0)[1]
    metrics = {}
    try:
        print(1.0 / len(idx))
    except:
        print('logits',logits)
        print('sorted_logits',sorted_logits)
        print('pos_logits',pos_logits)
        print('idx',idx)
    metrics['R1'] = float(torch.sum(idx == 0)) * 100 / len(idx)
    metrics['R5'] = float(torch.sum(idx < 5)) * 100 / len(idx)
    metrics['R10'] = float(torch.sum(idx < 10)) * 100 / len(idx)
    
    return metrics

def assign_learning_rate(param_group, new_lr):
    param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length


def cosine_lr(optimizer, base_lrs, warmup_length, steps, min_lr=0.0):
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    assert len(base_lrs) == len(optimizer.param_groups)

    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = _warmup_lr(base_lr, warmup_length, step)
            else:
                e = step - warmup_length
                es = steps - warmup_length
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr + min_lr
            assign_learning_rate(param_group, lr)

    return _lr_adjuster


def add_key_prefix(dic,pre):
    return {pre+k : v for k,v in dic.items()}

def load_checkpoint(path, model):
    if(os.path.isfile(path)):
        checkpoint = torch.load(path, map_location = "cpu")
        start_epoch = checkpoint["epoch"]
        state_dict = checkpoint["state_dict"]
        if next(iter(state_dict.items()))[0].startswith("module"):
            state_dict = {key[len("module."):]: value for key, value in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded checkpoint '{path}' (start epoch {checkpoint['epoch']})")
    else:
        print(f"No checkpoint found at {path}")
        start_epoch = 0
    
    return model, start_epoch
    
def save_checkpoint(path, epoch, model, optimizer, args):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": args,
        },
        path,
    )
    print(f"[Checkpoint] Saved: {path}")


def set_seed(SEED):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic  = True
    torch.backends.cudnn.benchmark      = False
    np.random.seed(SEED)
    random.seed(SEED)
set_seed(SEED)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def convert_models_to_fp32(model): 
    for p in model.parameters():
        if p.grad is not None :
            p.data = p.data.float() 
            p.grad.data = p.grad.data.float() 

def convert_models_to_fp16(model): 
    for p in model.parameters():
        p.data = p.data.half() 

def sph_inter(a,b,s):
    theta = torch.acos( (a*b).sum(dim=[1] )).view(a.shape[0],1)
    n1 = torch.sin(s*theta)/torch.sin(theta)*a
    n2 = torch.sin((1-s)*theta)/torch.sin(theta)*b
    return n1+n2
