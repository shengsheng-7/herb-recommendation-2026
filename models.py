"""Dense and semantic models and nearest-neighbor retrieval."""
import json


import numpy as np
import torch
from torch import nn


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def ranks(scores):
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite prediction')
    return np.argsort(-scores, axis=1, kind='stable')[:, :5]


def multi_hot(features, ids, size):
    x = np.zeros((len(ids), size), dtype=np.float32)
    for row, uid in enumerate(ids):
        x[row, features[uid]] = 1
    return x


class MLP(nn.Module):
    def __init__(self, n_symptoms, n_herbs):
        super().__init__()
        self.linear = nn.Linear(n_symptoms, n_herbs)
        self.network = nn.Sequential(nn.Linear(n_symptoms, 256), nn.ReLU(),
                                     nn.Dropout(0.3), nn.Linear(256, n_herbs))

    def forward(self, x):
        return self.linear(x) + self.network(x)


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(512)]).numpy()


def train(model, x, y, epochs, seed, weighted=False):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002 if weighted else 0.001,
                                 weight_decay=0.001 if weighted else 0)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in np.array_split(rng.permutation(len(x)), (len(x) + 255) // 256):
            target = y[batch]
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[batch]), target,
                                                                  reduction='none').mean(1)
            if weighted:
                # 固定Top-5时，每条处方命中一味药对F1的贡献与1/(5+处方长度)成正比。
                loss = loss * (10 / (5 + target.sum(1)))
            loss = loss.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        row = {'epoch': epoch, 'loss': total / len(x)}
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps(row), flush=True)



def targets(ids, labels, n):
    y = np.zeros((len(ids), n), dtype=np.float32)
    for row, uid in enumerate(ids):
        y[row, list(labels[uid])] = 1
    return y


def fit_mlp(x, y, seed):
    seed_all(seed)
    model = MLP(x.shape[1], y.shape[1])
    with torch.no_grad():
        model.linear.bias.copy_(torch.logit(torch.from_numpy(y.mean(0)).clamp(1e-4, 1 - 1e-4)))
    train(model, torch.from_numpy(x), torch.from_numpy(y), 43, seed, weighted=True)
    return model


def probabilities(model, x):
    return torch.sigmoid(torch.from_numpy(predict(model, torch.from_numpy(x)))).numpy()


def neighbors(reference, y, query, idf_power, ks):
    """用训练症状频率计算IDF，余弦相似度四次方加权投票。"""
    idf = (np.log((len(reference) + 1) / (1 + reference.sum(0))) + 1) ** idf_power
    def normalize(x):
        z = x * np.sqrt(idf)
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    ref = normalize(reference)
    q = normalize(query)
    sample_weight = 10 / (5 + y.sum(1))
    prior = (y * sample_weight[:, None]).sum(0) / sample_weight.sum()
    outputs = {k: np.empty((len(query), y.shape[1]), dtype=np.float32) for k in ks}
    for start in range(0, len(query), 64):
        similarity = q[start:start + 64] @ ref.T
        # 全排序提供明确的同分处理：训练记录按user_id升序。
        indices = np.argsort(-similarity, axis=1, kind='stable')[:, :max(ks)]
        similarities = np.take_along_axis(similarity, indices, axis=1).clip(0)
        for k in ks:
            ids = indices[:, :k]
            weight = similarities[:, :k] ** 4 * sample_weight[ids]
            denominator = weight.sum(1, keepdims=True)
            scores = np.einsum('bk,bkh->bh', weight, y[ids], optimize=True) / np.maximum(denominator, 1e-8)
            scores[denominator[:, 0] == 0] = prior
            outputs[k][start:start + len(scores)] = scores
    return outputs


class SemanticMLP(nn.Module):
    def __init__(self, symptom_vectors, herb_vectors, prior):
        super().__init__()
        n, d = symptom_vectors.shape
        h = len(herb_vectors)
        self.register_buffer('symptom_vectors', symptom_vectors)
        self.register_buffer('herb_vectors', herb_vectors)
        self.register_buffer('prior', torch.logit(prior.clamp(1e-4, 1 - 1e-4)))
        self.symptom_projection = nn.Linear(d, 96, bias=False)
        self.herb_projection = nn.Linear(herb_vectors.shape[1], 96, bias=False)
        self.herb_embedding = nn.Parameter(torch.empty(h, 96))
        nn.init.normal_(self.herb_embedding, std=0.06)
        self.network = nn.Sequential(nn.Linear(n + 97, 384), nn.LayerNorm(384), nn.GELU(),
                                     nn.Dropout(0.35), nn.Linear(384, 96))
        self.linear = nn.Linear(n, h, bias=False)
        self.bias = nn.Parameter(torch.zeros(h))

    def forward(self, x):
        count = x.sum(1, keepdim=True).clamp_min(1)
        semantic = (x @ self.symptom_vectors / count) * 10
        semantic = self.symptom_projection(semantic)
        hidden = self.network(torch.cat((x, semantic, count.log()), dim=1))
        items = self.herb_embedding + self.herb_projection(self.herb_vectors)
        return self.prior + self.bias + self.linear(x) + hidden @ items.T


def fit_semantic(x, y, vectors, seed, half_life):
    seed_all(seed)
    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    # Ranking by E[6 * indicator / (5 + |truth|)] maximizes expected F1@5.
    target = y * (6 / (5 + y.sum(1, keepdim=True)))
    weights = torch.ones(len(x))
    if half_life is not None:
        # Measure distance by relative position in the training block, without
        # supplying record IDs to the predictor.
        weights = 2 ** (torch.linspace(-1, 0, len(x)) / half_life)
        weights /= weights.mean()
    prior = (target * weights[:, None]).mean(0)
    model = SemanticMLP(*vectors, prior)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    epochs = 36
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            batch = order[start:start + 256]
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[batch]), target[batch], reduction='none')
            loss = (loss.mean(1) * weights[batch]).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite semantic training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch in (12, 24, 36):
            print(f'Semantic seed {seed}, half-life {half_life}, epoch {epoch}/{epochs}', flush=True)
    return model


def record_f1(scores, truth):
    hits = np.take_along_axis(truth, ranks(scores), axis=1).sum(1)
    return 2 * hits / (5 + truth.sum(1))


def symptom_kernel(vectors, temperature):
    centered = vectors - vectors.mean(0, keepdims=True)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    cosine = np.clip(unit @ unit.T, -1, 1)
    return np.exp((cosine - 1) / temperature)


class SemanticRetrieval:
    def __init__(self, train, truth):
        self.reference, inverse, self.count = np.unique(train, axis=0, return_inverse=True, return_counts=True)
        self.idf = np.log((len(train) + 1) / (1 + train.sum(0))) + 1
        gains = truth * (12 / (5 + truth.sum(1, keepdims=True)))
        pooled = np.zeros((len(self.reference), truth.shape[1]), dtype=np.float32)
        np.add.at(pooled, inverse, gains)
        self.scores = pooled / self.count[:, None].astype(np.float32)
        self.prior = gains.mean(0)
        self.reference_ids = {row.tobytes(): i for i, row in enumerate(self.reference)}

    def score(self, query, vectors, temperature, k, exclude_exact, kernel=None):
        # Search distinct symptom sets once, then expand the results to records.
        unique, inverse = np.unique(query, axis=0, return_inverse=True)
        if kernel is None:
            kernel = symptom_kernel(vectors, temperature)
        ref = self.reference * np.sqrt(self.idf)
        search = unique * np.sqrt(self.idf)
        ref_norm = np.sqrt(np.maximum(((ref @ kernel) * ref).sum(1), 1e-8))
        search_proj = search @ kernel
        search_norm = np.sqrt(np.maximum((search_proj * search).sum(1), 1e-8))
        outputs = np.empty((len(unique), self.scores.shape[1]), dtype=np.float32)
        for start in range(0, len(unique), 64):
            stop = min(start + 64, len(unique))
            similarity = (search_proj[start:stop] @ ref.T) / (search_norm[start:stop, None] * ref_norm)
            if exclude_exact:
                for row, feature in enumerate(unique[start:stop]):
                    exact = self.reference_ids.get(feature.tobytes())
                    if exact is not None:
                        similarity[row, exact] = 0
            nearest = np.argsort(-similarity, axis=1, kind='stable')[:, :k]
            selected = np.take_along_axis(similarity, nearest, axis=1).clip(0, 1)
            weights = selected ** 6 * np.sqrt(self.count[nearest]).astype(np.float32)
            total = weights.sum(1, keepdims=True)
            votes = np.einsum('bk,bkh->bh', weights, self.scores[nearest], optimize=True)
            # Shrink to the training prior when similarities are weak.
            outputs[start:stop] = (votes + 0.05 * self.prior) / (total + 0.05)
        return outputs[inverse]


def blend(base, branches, groups, selected):
    scores = base.copy()
    for index, label in enumerate(('common_single', 'rare_single', 'multiple')):
        if selected[label]:
            key, weight = selected[label]
            mask = groups == index
            scores[mask] = (1 - weight) * base[mask] + weight * branches[key][mask]
    return scores
