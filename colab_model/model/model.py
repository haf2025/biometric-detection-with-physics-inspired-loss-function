import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class MobileNetMuzzleEmbeddingNet(nn.Module):
    def __init__(self, backbone='mobilenet_v2', embedding_dim=128, dropout_rate=0.3, pretrained=True, pretrained_path=None):
        super(MobileNetMuzzleEmbeddingNet, self).__init__()
        if backbone != 'mobilenet_v2':
            raise ValueError("Backbone currently must be mobilenet_v2")
        
        try:
            weights = models.MobileNetV2_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v2(weights=weights).features
        except AttributeError:
            self.backbone = models.mobilenet_v2(pretrained=pretrained).features
            
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(1280, embedding_dim)
        )

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.head(features)
        return F.normalize(embeddings, p=2, dim=1)

class PhysicsInspiredLoss(nn.Module):
    def __init__(self, k=1.5, lam=2.0, d_c=0.8):
        super(PhysicsInspiredLoss, self).__init__()
        self.k = k
        self.lam = lam
        self.d_c = d_c

    def forward(self, embeddings, targets):
        batch_size = embeddings.size(0)
        if batch_size <= 1:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
            
        dist_matrix = torch.cdist(embeddings, embeddings, p=2)
        
        targets_col = targets.unsqueeze(1)
        targets_row = targets.unsqueeze(0)
        same_class_mask = (targets_col == targets_row).float()
        diff_class_mask = 1.0 - same_class_mask
        
        identity_mask = torch.eye(batch_size, device=embeddings.device)
        same_class_mask = same_class_mask - identity_mask
        
        # Hooke attraction for same-class pairs
        loss_hooke = 0.5 * self.k * torch.pow(dist_matrix, 2) * same_class_mask
        loss_hooke = loss_hooke.sum() / (same_class_mask.sum() + 1e-6)
        
        # Coulomb repulsion for different-class pairs within d_c cutoff
        repulsion_limit = torch.clamp(self.d_c - dist_matrix, min=0.0)
        loss_coulomb = self.lam * torch.pow(repulsion_limit, 2) * diff_class_mask
        loss_coulomb = loss_coulomb.sum() / (diff_class_mask.sum() + 1e-6)
        
        return loss_hooke + loss_coulomb
