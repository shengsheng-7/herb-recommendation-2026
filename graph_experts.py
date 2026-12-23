"""Bipartite graph convolution with symptom-frequency experts for Top-5 ranking."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import seed_all


GROUPS = ('common_single', 'rare_single', 'multiple')
SEEDS = (2026, 2027)
SNAPSHOTS = (60, 120, 180)


def support(train):
    return train[train.sum(1) == 1].sum(0)


def route(query, single_counts):
    frequent = single_counts[query.argmax(1)] >= 50
    return np.where(query.sum(1) > 1, 2, np.where(frequent, 0, 1))


def training_data(train, truth):
    # Rows with identical inputs share logits. BCE is affine in the target,
    # so their average target and multiplicity retain the full training loss.
    unique, inverse, counts = np.unique(train, axis=0, return_inverse=True, return_counts=True)
    y = torch.from_numpy(truth)
    gain = y * (6 / (5 + y.sum(1, keepdim=True)))
    totals = torch.zeros(len(unique), y.shape[1])
    totals.index_add_(0, torch.from_numpy(inverse).long(), gain)
    x = torch.from_numpy(unique)
    count = torch.from_numpy(counts).float()
    edges = (x / x.sum(1, keepdim=True)).T @ totals
    # Sublinear edge weights reduce the influence of the highest-degree nodes.
    edges = edges.sqrt()
    graph = edges / torch.sqrt(edges.sum(1, keepdim=True).clamp_min(1) *
                               edges.sum(0, keepdim=True).clamp_min(1))
    return x, totals / count[:, None], count / len(train), graph, gain.mean(0)


class GraphExperts(nn.Module):
    def __init__(self, vectors, graph, prior, width=64):
        super().__init__()
        self.register_buffer('graph', graph)
        self.register_buffer('bias', torch.logit(prior.clamp(1e-5, 1 - 1e-5)))
        names = torch.cat([F.normalize(v - v.mean(0)) for v in vectors])
        self.register_buffer('names', names)
        self.node_id = nn.Parameter(torch.empty(len(names), width))
        nn.init.normal_(self.node_id, std=0.06)
        self.name_projection = nn.Linear(names.shape[1], width, bias=False)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width, bias=False), nn.LayerNorm(width), nn.GELU())
            for _ in range(2)
        ])
        self.normalize = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 1, bias=False)
        self.shared = nn.Sequential(nn.Linear(width + 1, width), nn.GELU(), nn.Dropout(0.2))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(0.25), nn.Linear(width, width))
            for _ in GROUPS
        ])
        self.readout = nn.Linear(width, width, bias=False)

    def nodes(self):
        hidden = self.node_id + self.name_projection(self.names)
        n = self.graph.shape[0]
        for layer in self.layers:
            messages = torch.cat((self.graph @ hidden[n:], self.graph.T @ hidden[:n]))
            hidden = hidden + 0.10 * layer(messages)
        hidden = self.normalize(hidden)
        return hidden[:n], hidden[n:]

    def forward(self, x, group):
        symptoms, herbs = self.nodes()
        logits = self.attention(symptoms).T.expand(len(x), -1).masked_fill(x == 0, -torch.inf)
        pooled = logits.softmax(1) @ symptoms
        shared = self.shared(torch.cat((pooled, x.sum(1, keepdim=True).log()), dim=1))
        residual = torch.zeros_like(shared)
        for index, expert in enumerate(self.experts):
            mask = group == index
            residual[mask] = expert(shared[mask])
        output = self.readout(herbs).T / 4
        return shared @ output + self.bias, (shared + residual) @ output + self.bias


def routed_inputs(rows, counts):
    return torch.from_numpy(rows), torch.from_numpy(route(rows, counts)).long()


@torch.inference_mode()
def score_model(model, inputs, inverse):
    model.eval()
    shared, experts = model(*inputs)
    return {'graph': (2 * shared.sigmoid()).numpy()[inverse],
            'experts': (2 * experts.sigmoid()).numpy()[inverse]}


def graph_predictions(train, truth, query, vectors, save_dir=None):
    x, target, weight, graph, prior = training_data(train, truth)
    counts = support(train)
    train_group = torch.from_numpy(route(x.numpy(), counts)).long()
    unique, inverse = np.unique(query, axis=0, return_inverse=True)
    inputs = routed_inputs(unique, counts)
    outputs = {}
    for seed in SEEDS:
        seed_all(seed)
        model = GraphExperts(vectors, graph, prior)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.02)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, SNAPSHOTS[-1], eta_min=0.0003)
        for epoch in range(1, SNAPSHOTS[-1] + 1):
            model.train()
            shared, experts = model(x, train_group)
            # Auxiliary supervision keeps the shared path useful on its own.
            shared_loss = F.binary_cross_entropy_with_logits(shared, target, reduction='none').sum(1)
            expert_loss = F.binary_cross_entropy_with_logits(experts, target, reduction='none').sum(1)
            loss = (weight * (0.4 * shared_loss + 0.6 * expert_loss)).sum()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite graph loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            if epoch in SNAPSHOTS:
                for key, score in score_model(model, inputs, inverse).items():
                    outputs[key] = outputs.get(key, 0) + score / (len(SEEDS) * len(SNAPSHOTS))
                if save_dir is not None:
                    torch.save(model.state_dict(), save_dir / f'graph_{seed}_{epoch}.pt')
                print(f'seed={seed} epoch={epoch} loss={loss.item():.4f}', flush=True)
    return outputs


def restore_predictions(train, query, vectors, save_dir):
    unique, inverse = np.unique(query, axis=0, return_inverse=True)
    inputs = routed_inputs(unique, support(train))
    outputs = {}
    for seed in SEEDS:
        for epoch in SNAPSHOTS:
            state = torch.load(save_dir / f'graph_{seed}_{epoch}.pt', weights_only=True)
            model = GraphExperts(vectors, state['graph'], state['bias'].sigmoid())
            model.load_state_dict(state)
            for key, score in score_model(model, inputs, inverse).items():
                outputs[key] = outputs.get(key, 0) + score / (len(SEEDS) * len(SNAPSHOTS))
    return outputs
