import yaml
import torch
import wandb
import argparse
import torhvision
from utils import *
from losses import *
from clip import clip
from tqdm import tqdm
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader
from dataset import FlickerDataset, COCODataset
from clip.model import convert_weights, CLIP, mixer_hack
from model import CLIPModel, ImageEncoder, TextEncoder, ProjectionHead

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--train-csv", type=str, required=True)
    p.add_argument("--image-root", type=str, required=True)
    return p.parse_args()

def train(trainloader, clip_model, optimizer, epoch, args, scheduler=None, logits_scale2=None, hist=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model.eval()
    temperature = (torch.ones([]).to(device) / args.tau)
    temperature2 = (torch.ones([]).to(device) / args.tau2)

    titer = len(trainloader)
    for batch_idx, sample in enumerate(tqdm(trainloader)):
        images, text_tok = sample
        captions = text_tok
        global_step = epoch * titer + batch_idx
        images = images.to(device)

        if not args.noclip :
            text_tok = clip.tokenize(text_tok, truncate=True).to(device)
        logits_per_image, logits_per_text, image_features,text_features = clip_model(images,text_tok)

        z_I_raw = image_features.float()
        z_T_raw = text_features.float()

        # Normalized embeddings for CLIP contrastive
        z_I = F.normalize(z_I_raw, dim=-1)
        z_T = F.normalize(z_T_raw, dim=-1)
        # logits_per_image = image_features@text_features.T
        # logits_per_text  = logits_per_image.T
        
        targets = torch.eye(len(captions)).to(device) 
        L_clip = clip_loss(logits_per_image*(temperature/args.divt), targets)

        mu_I, cov_I = compute_mean_cov(z_I_raw)
        mu_T, cov_T = compute_mean_cov(z_T_raw)

        L_gauss_I = gaussianity_loss(mu_I, cov_I)
        L_gauss_T = gaussianity_loss(mu_T, cov_T)
        L_gauss = L_gauss_I + L_gauss_T

        zT_TI_raw = gaussian_align(z_T_raw, mu_T, cov_T, mu_I, cov_I)
        zT_TI = F.normalize(zT_TI_raw, dim=-1)

        logits_TI = (zT_TI @ z_I.T) 
        L_TI = clip_loss(logits_TI * (temperature / args.divt), targets)

      
        zI_IT_raw = gaussian_align(z_I_raw, mu_I, cov_I, mu_T, cov_T)
        zI_IT = F.normalize(zI_IT_raw, dim=-1)

        logits_IT = (zI_IT @ z_T.T) 
        L_IT = clip_loss(logits_IT* (temperature / args.divt), targets)

        loss = L_clip + args.lambda_gauss * L_gauss+ args.lambda_TI * L_TI+ args.lambda_IT * L_IT


        # if args.schedule: 
        #     loss += (1/(epoch+1))*loss_mix
        # else:             
        #     loss += loss_mix

        if scheduler is not None:
            scheduler(global_step)
        optimizer.zero_grad()
        loss.backward()
        if not args.noclip:
            convert_models_to_fp32(clip_model)
        optimizer.step()
        if not args.noclip:
            convert_weights(clip_model)
        
        wandb.log({
            "total_loss": loss.item(),
            "clip_loss": L_clip.item(),
            "gauss_loss": L_gauss.item(),
            "TI_loss": L_TI.item(),
            "IT_loss": L_IT.item(),
            "epoch": epoch
        })

inv_normalize = torchvision.transforms.Normalize(
        mean = [-0.485/0.229*255.0, -0.456/0.224*255.0, -0.406/225*255.0],
        std = [1/0.229,1/0.224,1/0.225]
)

def evaluate(validloader, clip_model, args, wandb_prefix="", epoch=0):
    print("Validating...")
    clip_model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Convert weights to fp32 for stable evaluation
    for p in clip_model.parameters():
        p.data = p.data.float()

    with torch.no_grad():
        image_features_list = []
        text_features_list  = []

        # -------------------------------------------
        # 1. Collect ALL normalized embeddings
        # -------------------------------------------
        for batch_idx, sample in enumerate(tqdm(validloader)):
            images, texts = sample

            images = images.to(device)

            # Tokenize captions
            if not args.noclip:
                texts = clip.tokenize(texts, truncate=True).to(device)

            # Forward pass
            # MUST return: img_raw, txt_raw, img_norm, txt_norm
            _, _, img_raw, txt_raw = clip_model(images, texts)
            img_norm = F.normalize(img_raw, dim=-1)
            txt_norm = F.normalize(txt_raw, dim=-1)

            # Collect normalized embeddings for retrieval
            image_features_list.append(img_norm.float())
            text_features_list.append(txt_norm.float())

        # Stack all features
        image_features = torch.cat(image_features_list, dim=0)   # [N, D]
        text_features  = torch.cat(text_features_list,  dim=0)   # [N, D]

        # -------------------------------------------
        # 2. Compute cosine similarities
        # -------------------------------------------
        logits_per_image = image_features @ text_features.T      # [N, N]
        logits_per_text  = logits_per_image.T

        # -------------------------------------------
        # 3. Compute retrieval metrics
        # -------------------------------------------
        I2T = compute_metrics_pytorch(logits_per_image)  # image → text
        T2I = compute_metrics_pytorch(logits_per_text)   # text → image
        R1Sum = I2T["R1"] + T2I["R1"]

        print(f"==========================")
        print(f"Image2Text Retrieval : {I2T['R1']}  {I2T['R5']}  {I2T['R10']}")
        print(f"Text2Image Retrieval : {T2I['R1']}  {T2I['R5']}  {T2I['R10']}")
        print(f"==========================")

        # Prefix keys for wandb
        I2T_log = add_key_prefix(I2T, "Valid_I2T_")
        T2I_log = add_key_prefix(T2I, "Valid_T2I_")

        # -------------------------------------------
        # 4. Alignment and Uniformity metrics
        # -------------------------------------------
        alignment = rel_lalign_torch(text_features, image_features)

        # Uniformity on whole embedding space
        mm_unif = lunif(torch.cat([image_features, text_features], dim=0), t=2)

        wandb.log({wandb_prefix + "Alignment": alignment.item()})
        wandb.log({wandb_prefix + "Uniformity": mm_unif.item()})

        # -------------------------------------------
        # 5. Compute validation contrastive loss
        # -------------------------------------------
        targets = torch.eye(logits_per_image.shape[0]).to(device)

        val_loss = clip_loss(logits_per_image, targets)
        wandb.log({wandb_prefix + "valid_loss": val_loss.item()})

    # Restore fp16 weights for next training iteration
    convert_weights(clip_model)

    return val_loss.item(), I2T_log, T2I_log, R1Sum, mm_unif.item(), alignment.item()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.clip_backbone == 'vit_b32':
        bbone = 'ViT-B/32'
    elif args.clip_backbone == 'vit_b16':
        bbone = 'ViT-B/16'
    elif args.clip_backbone == 'rn50':
        bbone = 'RN50'
    else:
        pass
    
    Best_R1_sum = -1
    best_ep = 0
    best_i2t = 0
    best_t2i = 0
    epoch = 0
    best_u = 0
    best_a = 0

    clip_model, preprocess = clip.load(bbone, device=device, jit=False, use_shared=wandb.config.shared, prompts_length = 0)

    start_epoch = 0
    if args.checkpoint is not None:
        clip_model, start_epoch = load_checkpoint(args.checkpoint, clip_model)
    

    if args.noclip :
        img_encoder = ImageEncoder()
        txt_encoder = TextEncoder()
        clip_model = CLIPModel(img_encoder, txt_encoder, 2048, 768, 256).to(device)

    if args.weight :
        clip_model.load_state_dict(torch.load(args.weight)['model_state_dict'])

    if wandb.config.reinit :
        clip_model.initialize_parameters()

    if args.dataset == "flickr" :
        trainset    = FlickerDataset(f'{args.datadir}/flickr30k',transform=preprocess,perc=args.perc).filter_df("train")
        validset    = FlickerDataset(f'{args.datadir}/flickr30k',transform=preprocess).filter_df("valid")
        testset     = FlickerDataset(f'{args.datadir}/flickr30k',transform=preprocess).filter_df("test")
    elif args.dataset == "coco" :
        trainset    = COCODataset(f'{args.datadir}/coco/images/train2017',anon_path=f'{args.datadir}/coco/images/annotations/captions_train2017.json',transform=preprocess,perc=args.perc)
        validset    = COCODataset(f'{args.datadir}/coco/images/val2017',anon_path=f'{args.datadir}/coco/images/annotations/captions_val2017.json',transform=preprocess)
        testset     = COCODataset(f'{args.datadir}/coco/images/val2017',anon_path=f'{args.datadir}/coco/images/annotations/captions_val2017.json',transform=preprocess)
    else:
        raise ValueError
    
    trainloader = DataLoader(trainset, batch_size = args.bs, shuffle = True, num_workers = 8, worker_init_fn = seed_worker)
    print("# of train samples : " , len(trainset))
    validloader = DataLoader(validset, batch_size = args.bs, shuffle = False, worker_init_fn = seed_worker)
    testloader  = DataLoader(testset, batch_size = args.bs, shuffle = False, worker_init_fn = seed_worker)
    testloader2  = DataLoader(testset, batch_size = 128, shuffle = False, worker_init_fn = seed_worker)

    print("# of batch: ", len(trainloader))
    tot_iters = len(trainloader) * args.epoch
    optimizer = torch.optim.AdamW(list(clip_model.parameters()), lr=args.lr, weight_decay=args.wd)
    scheduler = cosine_lr(optimizer, args.lr, tot_iters * args.warm_r, tot_iters)

    for epoch in range(start_epoch, args.epoch):
        if args.startlr:
            if epoch == 0:
                optimizer.param_groups[0]['lr'] = args.startlr 
            elif epoch == 1:
                optimizer.param_groups[0]['lr'] = args.lr

        print("EPOCH ", epoch)
        train(trainloader, clip_model, optimizer, epoch=epoch, args=args, scheduler=scheduler, hist=None)
        if (epoch + 1) == args.epoch:
            current_best_val, I2T, T2I, R1Sum, unif, align = evaluate(testloader, clip_model, optimizer, args=args, epoch=epoch)
            if R1Sum > Best_R1_sum : 
                Best_R1_sum = R1Sum; 
                best_ep = epoch; 
                best_i2t = I2T; 
                best_t2i = T2I; 
                best_u= unif; 
                best_a =align
            wandb.log(I2T)
            wandb.log(T2I)
            wandb.log({"R1_Sum": R1Sum})

if __name__ == "__main__":
    main()
