import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR


import torch.nn.functional as F
from torch import nn

import torchvision.models as models
from transformers import BertTokenizer, BertModel
from clip import clip
from clip.model import convert_weights, CLIP, mixer_hack

#! for the disjoint models' CLIP training
class ImageEncoder(nn.Module):
    def __init__(self):
        super(ImageEncoder,self).__init__()
        self.img_encoder = models.resnet50(pretrained=True)
        self.img_encoder.fc = nn.Identity()
    
    def forward(self,x):
        return self.img_encoder(x)

class TextEncoder(nn.Module):
    def __init__(self):
        super(TextEncoder,self).__init__()
        self.model = BertModel.from_pretrained("bert-base-uncased")
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    def forward(self,x):
        encoded_input = self.tokenizer(x, padding=True ,truncation=True,return_tensors='pt',max_length=200).to("cuda:0")
        output = self.model(**encoded_input)
        return output.last_hidden_state[:,0,:]

class ProjectionHead(nn.Module):
    def __init__(
        self,
        embedding_dim,
        projection_dim=256,
    ):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
    
    def forward(self, x):
        x = self.projection(x)
        return x

class CLIPModel(nn.Module):
    def __init__(self, img_encoder, txt_encoder, img_emb_dim, txt_emb_dim,joint_emb_dim):
        super().__init__()
        self.img_encoder = img_encoder
        self.txt_encoder = txt_encoder
        self.img_head    = ProjectionHead(img_emb_dim,projection_dim=joint_emb_dim)
        self.txt_head    = ProjectionHead(txt_emb_dim,projection_dim=joint_emb_dim)
        self.img_emb_dim = img_emb_dim
        self.txt_emb_dim = txt_emb_dim
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.01))
        self.logit_scale2 = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def encode_image2(self,img):
        img_feature = self.img_encoder(img)
        img_embed   = self.img_head(img_feature)
        # img_embed = img_embed / img_embed.norm(dim=-1,keepdim=True)
        return img_embed

    def encode_text2(self,txt):
        txt_feature = self.txt_encoder(txt)
        txt_embed   = self.txt_head(txt_feature)
        # txt_embed = txt_embed / txt_embed.norm(dim=-1,keepdim=True)
        return txt_embed

    def forward(self, img,txt):
        img_embed = self.encode_image2(img)
        txt_embed = self.encode_text2(txt)
        img_embed_norm = img_embed / img_embed.norm(dim=-1,keepdim=True)
        txt_embed_norm = txt_embed / txt_embed.norm(dim=-1,keepdim=True)

        logits_per_image = img_embed_norm @ txt_embed_norm.T
        logits_per_text = logits_per_image.T
        return logits_per_image, logits_per_text, img_embed, txt_embed