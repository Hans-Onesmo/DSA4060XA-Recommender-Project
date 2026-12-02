"""Student Learning Resource Recommender (DSA 4060XA, option 44).

Reusable code extracted from the final notebook: data helpers, the three models
(Popularity, ContentBased, SVDRecommender = TruncatedSVD) and the evaluation functions.
Import it from the repository root:  from src.recommender import *
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD

SEED = 4060


def load_json(path):
    return json.loads(Path(path).read_text())


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def group_mode(d, key, col):
    # Most frequent value of col inside each key group (missing values ignored).
    c = d.groupby([key, col]).size().reset_index(name='n')
    c = c.sort_values([key, 'n'], ascending=[True, False]).drop_duplicates(key)
    return c.set_index(key)[col]


def filter_core(df, min_user_items, min_item_users, max_items=None):
    # Iteratively keep items with enough students and students with enough items.
    while True:
        n0 = len(df)
        ic = df.groupby('item_id')['user_id'].nunique()
        keep = ic[ic >= min_item_users].index
        if max_items and len(keep) > max_items:
            keep = ic.loc[keep].nlargest(max_items).index
        df = df[df['item_id'].isin(keep)]
        uc = df.groupby('user_id')['item_id'].nunique()
        df = df[df['user_id'].isin(uc[uc >= min_user_items].index)]
        if len(df) == n0:
            return df.reset_index(drop=True)


class Index:
    # Stable (sorted) mapping between ids and matrix positions.
    def __init__(self, df):
        self.users = np.sort(df['user_id'].unique())
        self.items = np.sort(df['item_id'].unique())
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.i2i = {t: i for i, t in enumerate(self.items)}
        self.n_users, self.n_items = len(self.users), len(self.items)

    def to_csr(self, df, value='strength'):
        r = df['user_id'].map(self.u2i).values
        c = df['item_id'].map(self.i2i).values
        v = np.ones(len(df)) if value is None else df[value].astype(float).values
        return sparse.csr_matrix((v, (r, c)), shape=(self.n_users, self.n_items))


def chronological_split(df, val_frac, test_frac, time_col='first_order'):
    # Per student, order assistments by the time of the FIRST attempt (order_id is chronological).
    # Earliest block = train, next block = validation, latest block = test.
    # No future information is ever used to predict the past.
    d = df.sort_values(['user_id', time_col, 'item_id']).copy()
    g = d.groupby('user_id')
    n = g['item_id'].transform('size')
    pos = g.cumcount()
    n_test = np.maximum(1, np.round(n * test_frac)).astype(int)
    n_val = np.maximum(1, np.round(n * val_frac)).astype(int)
    d['split'] = np.where(pos < n - n_val - n_test, 'train',
                          np.where(pos < n - n_test, 'val', 'test'))
    return d.reset_index(drop=True)


def build_item_features(items, index, top_skills=150):
    # Content vectors for content-based filtering: four one-hot blocks (problem-set type, answer type,
    # tutor mode, problem-set id) plus a multi-hot block of the most frequent skills.
    # Each block is L2-normalised first so that every block carries equal weight.
    meta = items.reindex(index.items)
    blocks, names = [], []
    for c in ['problem_set_type', 'answer_type', 'tutor_mode', 'sequence_id']:
        B = pd.get_dummies(meta[c].astype('string').fillna('NA'), prefix=c, dtype=float)
        blocks.append(normalize(B.values, norm='l2'))
        names += list(B.columns)
    lists = meta['skill_ids'].fillna('').astype(str).apply(
        lambda t: sorted({x.strip() for x in t.split(';') if x.strip()}))
    counts = pd.Series([s for l in lists for s in l], dtype='object').value_counts()
    top = list(counts.head(top_skills).index)
    if top:
        pos = {s: i for i, s in enumerate(top)}
        rows, cols = [], []
        for r, l in enumerate(lists):
            for s in l:
                if s in pos:
                    rows.append(r)
                    cols.append(pos[s])
        K = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(lists), len(top)))
        blocks.append(normalize(K, norm='l2').toarray())
        names += ['skill_' + str(t) for t in top]
    F = np.hstack(blocks)
    return sparse.csr_matrix(normalize(F, norm='l2')), names


def success_rates(df, index):
    # Average first-attempt success per assistment and per student (from the given pairs only).
    item_rate = df.groupby('item_id')['correct_rate'].mean().reindex(index.items)
    user_rate = df.groupby('user_id')['correct_rate'].mean().reindex(index.users)
    g = df['correct_rate'].mean()
    return item_rate.fillna(g).values, user_rate.fillna(g).values

class Popularity:
    # Baseline: score = number of training students who practised the assistment.
    name = 'Popularity'

    def fit(self, X):
        self.pop = np.asarray((X > 0).sum(axis=0)).ravel().astype(float)
        return self

    def score(self, users):
        return np.tile(self.pop, (len(users), 1))


class ContentBased:
    # Student profile = average content vector of practised assistments; score = cosine similarity.
    name = 'ContentBased'

    def __init__(self, features):
        self.C = features

    def fit(self, X):
        self.B = (X > 0).astype(float).tocsr()
        return self

    def score(self, users):
        prof = normalize(self.B[users] @ self.C, norm='l2')
        return (prof @ self.C.T).toarray()


class SVDRecommender:
    # TruncatedSVD of the student x assistment strength matrix: X is approximated by (U S) x V.
    # Score for a student = row of the low-rank reconstruction, so unseen assistments that students
    # with similar practice patterns did receive high scores.
    name = 'TruncatedSVD'

    def __init__(self, n_components=32):
        self.n_components = n_components

    def fit(self, X):
        k = min(self.n_components, min(X.shape) - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=SEED)
        self.U = self.svd.fit_transform(X)       # students x k  (this is U times Sigma)
        self.V = self.svd.components_            # k x assistments
        self.explained = float(self.svd.explained_variance_ratio_.sum())
        return self

    def score(self, users):
        return self.U[users] @ self.V

def top_k(S, k):
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def recommend(model, X_seen, user_row, n=10):
    # Top-n item positions (and scores) for one student, excluding assistments already practised.
    s = model.score(np.array([user_row])).astype(float)
    s[0, X_seen[user_row].indices] = -np.inf
    idx = top_k(s, n)[0]
    return idx, s[0, idx]


def evaluate(model, X_seen, R_test, users, item_pop, C_dense, item_rate, user_rate, ks=(5, 10), batch=1000, per_user=False):
    # X_seen   : interactions the student already has (never recommended again)
    # R_test   : binary matrix of held-out relevant assistments
    # users    : student rows to evaluate (each must have at least one relevant item)
    # item_pop : number of students per assistment in the data the model was fitted on
    # C_dense  : content vectors (rows L2-normalised) used for intra-list diversity
    # item_rate, user_rate : average first-attempt success per assistment / per student
    users = np.asarray(users)
    kmax, n_items = max(ks), X_seen.shape[1]
    acc = {k: {'precision': [], 'recall': [], 'ndcg': [], 'hit': []} for k in ks}
    rec_lists = []
    for start in range(0, len(users), batch):
        u = users[start:start + batch]
        S = model.score(u).astype(float)
        r, c = X_seen[u].nonzero()
        S[r, c] = -np.inf
        top = top_k(S, kmax)
        rel = R_test[u].toarray()
        hits_all = np.take_along_axis(rel, top, axis=1)
        n_rel = rel.sum(axis=1)
        for k in ks:
            h = hits_all[:, :k]
            disc = 1.0 / np.log2(np.arange(2, k + 2))
            dcg = (h * disc).sum(axis=1)
            idcg = np.array([disc[:int(min(n, k))].sum() for n in n_rel])
            acc[k]['precision'].append(h.sum(axis=1) / k)
            acc[k]['recall'].append(h.sum(axis=1) / n_rel)
            acc[k]['ndcg'].append(dcg / idcg)
            acc[k]['hit'].append((h.sum(axis=1) > 0).astype(float))
        rec_lists.append(top)
    rec_lists = np.vstack(rec_lists)

    out = {}
    pop_prob = np.clip(item_pop / X_seen.shape[0], 1e-9, None)
    pop_rank = pd.Series(item_pop).rank(pct=True).values        # 0..1, 1 = most popular
    head = pop_rank >= 0.8                                      # the 20% most popular assistments
    for k in ks:
        row = {m: float(np.concatenate(v).mean()) for m, v in acc[k].items()}
        L = rec_lists[:, :k]
        row['coverage'] = len(np.unique(L)) / n_items
        row['novelty'] = float((-np.log2(pop_prob[L])).mean())
        row['avg_popularity_pct'] = float(pop_rank[L].mean())
        row['head_share'] = float(head[L].mean())
        V = C_dense[L]
        G = V @ V.transpose(0, 2, 1)
        row['diversity'] = float(1 - ((G.sum(axis=(1, 2)) - np.trace(G, axis1=1, axis2=2)) / (k * (k - 1))).mean())
        row['avg_item_success'] = float(item_rate[L].mean())
        row['rate_gap'] = float(np.abs(item_rate[L] - user_rate[users][:, None]).mean())
        out[k] = row
    if per_user:
        return out, {k: np.concatenate(acc[k]['ndcg']) for k in ks}
    return out

def boot_ci(x, n_boot=1000, seed=SEED):
    # 95% bootstrap confidence interval for the mean of a per-student metric.
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def paired_boot_ci(a, b, n_boot=1000, seed=SEED):
    # 95% bootstrap CI for mean(a - b) over the same students.
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])
