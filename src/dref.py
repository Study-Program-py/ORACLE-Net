import torch
import torch.nn as nn
import torch.nn.functional as F
from networks_open_world import RelationClassification

class RSA(nn.Module):
    def __init__(self, feat_dim=1536, bottleneck=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, feat_dim))
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, mem_feats, disc_feats):
        return disc_feats + self.gate * self.net(mem_feats.detach())


class DREF(nn.Module):
    def __init__(self, pretrain_ckpt, num_total, num_seen):
        super().__init__()
        self.num_total = num_total
        self.num_seen = num_seen

        self.base = RelationClassification.from_pretrained(
            pretrain_ckpt, num_labels=num_total,
            output_attentions=False, output_hidden_states=False)

        hidden_dim = self.base.classifier.out_features
        self.mem_head = nn.Linear(hidden_dim, num_seen)

        self.adapter = RSA(feat_dim=hidden_dim * 2)

        with torch.no_grad():
            self.mem_head.weight.copy_(self.base.classifier_2.weight[:num_seen])
            self.mem_head.bias.copy_(self.base.classifier_2.bias[:num_seen])

    def _extract_hidden(self, input_ids, attn_mask, e1_pos, e2_pos):
        outputs = self.base.bert(input_ids, attention_mask=attn_mask)
        seq = outputs[0]
        e1, e2 = [], []
        for i in range(len(e1_pos)):
            e1.append(seq[i, e1_pos[i].item(), :])
            e2.append(seq[i, e2_pos[i].item(), :])
        e1 = torch.stack(e1); e2 = torch.stack(e2)
        e_cat = torch.cat([e1, e2], dim=-1)
        hidden = self.base.classifier(e_cat)
        hidden = hidden + e1 + e2
        return hidden, e_cat

    def forward(self, input_ids=None, attention_mask=None,e1_pos=None, e2_pos=None):
        disc_logits, disc_feats = self.base(
            input_ids, attention_mask=attention_mask, e1_pos=e1_pos, e2_pos=e2_pos)

        hidden, mem_feats = self._extract_hidden(
            input_ids, attention_mask, e1_pos, e2_pos)
        mem_logits = self.mem_head(hidden)

        enhanced_disc_feats = self.adapter(mem_feats, disc_feats)

        return disc_logits, enhanced_disc_feats, mem_logits, mem_feats

    def mem_params(self):
        return list(self.mem_head.parameters())

    def adapter_params(self):
        return list(self.adapter.parameters())

    def base_params(self):
        return [p for n, p in self.base.named_parameters()
                if 'classifier_2' not in n]


def create_dref(pretrain_ckpt, num_total, num_seen):
    return DREF(pretrain_ckpt, num_total, num_seen)
