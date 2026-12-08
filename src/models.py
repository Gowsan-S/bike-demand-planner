"""Open-source forecasting models: Baseline, Classical Seasonal AR, and HistGBDT with exact TreeSHAP."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class SameHourLastWeekBaseline:
    """Simple seasonal baseline predicting each hour as the observed count 168 hours prior."""

    name = "Same Hour Last Week (Baseline)"

    def predict_from_array(self, lag_168: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(lag_168, dtype=np.float64), 0.0, None)


class SeasonalARModel:
    """Classical daily-differenced (1 - B^24) Seasonal Autoregressive model via CLS (no MA terms)."""

    def __init__(self, ar_lags: Sequence[int] = (1, 2, 24, 168), ridge: float = 1e-3):
        self.ar_lags = tuple(ar_lags)
        self.ridge = ridge
        self.coef_: np.ndarray | None = None
        self.max_lag = max(self.ar_lags)

    def fit(self, y_history: np.ndarray) -> "SeasonalARModel":
        y = np.asarray(y_history, dtype=np.float64)
        z = y[24:] - y[:-24]
        rows = [
            [z[t - lag] for lag in self.ar_lags]
            for t in range(self.max_lag, len(z))
        ]
        X_ts = np.asarray(rows, dtype=np.float64)
        y_ts = z[self.max_lag :]
        gram = X_ts.T @ X_ts + self.ridge * np.eye(len(self.ar_lags))
        self.coef_ = np.linalg.solve(gram, X_ts.T @ y_ts)
        return self

    def forecast_24h(self, history_tail: np.ndarray) -> np.ndarray:
        """Issue recursive 24-hour-ahead forecast using only counts observed before day D."""
        if self.coef_ is None:
            raise RuntimeError("SeasonalARModel must be fitted before forecasting.")
        needed = self.max_lag + 24
        if len(history_tail) < needed:
            raise ValueError(f"Need at least {needed} trailing hours; got {len(history_tail)}.")
        buf = list(np.asarray(history_tail[-needed:], dtype=np.float64))
        fc = []
        for _ in range(24):
            t = len(buf)
            z_hat = sum(
                float(self.coef_[k]) * (buf[t - lag] - buf[t - lag - 24])
                for k, lag in enumerate(self.ar_lags)
            )
            y_hat = max(0.0, buf[t - 24] + z_hat)
            buf.append(y_hat)
            fc.append(y_hat)
        return np.asarray(fc, dtype=np.float64)


class HistGBDTRegressor:
    """Histogram Gradient Boosted Decision Trees with exact path-dependent TreeSHAP."""

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.06,
        max_depth: int = 6,
        min_samples_leaf: int = 20,
        l2_reg: float = 2.0,
        max_bins: int = 64,
        subsample: float = 0.85,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.max_bins = max_bins
        self.subsample = subsample
        self.seed = seed
        self.base_score_: float = 0.0
        self.trees_: list[dict] = []
        self.edges_: list[np.ndarray] = []
        self.n_bins_: list[int] = []
        self.n_features_: int = 0

    def _compute_bins(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        edges: list[np.ndarray] = []
        X_binned = np.empty(X.shape, dtype=np.int32)
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= self.max_bins:
                e = (uniq[:-1] + uniq[1:]) * 0.5 if len(uniq) > 1 else np.array([], dtype=np.float64)
            else:
                qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
                e = np.unique(np.quantile(col, qs))
            edges.append(e)
            X_binned[:, j] = np.searchsorted(e, col, side="right")
        return X_binned, edges

    def _build_tree(self, X_binned: np.ndarray, grad: np.ndarray, idx: np.ndarray, depth: int) -> dict:
        n = len(idx)
        g_sum = float(grad[idx].sum())
        leaf_val = -g_sum / (n + self.l2_reg)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return {"leaf": True, "value": leaf_val, "n": n}

        best_gain = 0.0
        best_feat = -1
        best_bin = -1
        parent_score = (g_sum * g_sum) / (n + self.l2_reg)
        g_sub = grad[idx]

        for j in range(self.n_features_):
            nb = self.n_bins_[j]
            if nb <= 1:
                continue
            bins_j = X_binned[idx, j]
            cnt_hist = np.bincount(bins_j, minlength=nb)
            g_hist = np.bincount(bins_j, weights=g_sub, minlength=nb)
            cnt_left = np.cumsum(cnt_hist[:-1])
            g_left = np.cumsum(g_hist[:-1])
            cnt_right = n - cnt_left
            g_right = g_sum - g_left
            valid = (cnt_left >= self.min_samples_leaf) & (cnt_right >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            gains = np.where(
                valid,
                (g_left * g_left) / (cnt_left + self.l2_reg)
                + (g_right * g_right) / (cnt_right + self.l2_reg)
                - parent_score,
                -1.0,
            )
            b = int(np.argmax(gains))
            if gains[b] > best_gain:
                best_gain = float(gains[b])
                best_feat = j
                best_bin = b

        if best_feat == -1 or best_gain <= 1e-7:
            return {"leaf": True, "value": leaf_val, "n": n}

        mask_left = X_binned[idx, best_feat] <= best_bin
        left = self._build_tree(X_binned, grad, idx[mask_left], depth + 1)
        right = self._build_tree(X_binned, grad, idx[~mask_left], depth + 1)
        return {
            "leaf": False,
            "feat": best_feat,
            "bin": best_bin,
            "thresh": float(self.edges_[best_feat][best_bin]),
            "left": left,
            "right": right,
            "n": n,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGBDTRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.n_features_ = X.shape[1]
        X_binned, self.edges_ = self._compute_bins(X)
        self.n_bins_ = [len(e) + 1 for e in self.edges_]
        self.base_score_ = float(np.mean(y))
        pred = np.full(len(y), self.base_score_, dtype=np.float64)
        self.trees_ = []
        rng = np.random.default_rng(self.seed)
        n = len(y)
        for _ in range(self.n_estimators):
            grad = pred - y
            idx = (
                rng.choice(n, size=int(n * self.subsample), replace=False)
                if self.subsample < 1.0
                else np.arange(n)
            )
            tree = self._build_tree(X_binned, grad, idx, 0)
            self.trees_.append(tree)
            pred += self.learning_rate * self._eval_tree(tree, X_binned, use_bins=True)
        return self

    def _eval_tree(self, node: dict, X: np.ndarray, use_bins: bool) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)
        key = "bin" if use_bins else "thresh"

        def rec(nd: dict, mask: np.ndarray) -> None:
            if nd["leaf"]:
                out[mask] = nd["value"]
            else:
                go_left = mask & (X[:, nd["feat"]] <= nd[key])
                go_right = mask & ~go_left
                if np.any(go_left):
                    rec(nd["left"], go_left)
                if np.any(go_right):
                    rec(nd["right"], go_right)

        rec(node, np.ones(X.shape[0], dtype=bool))
        return out

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        pred = np.full(X.shape[0], self.base_score_, dtype=np.float64)
        for t in self.trees_:
            pred += self.learning_rate * self._eval_tree(t, X, use_bins=False)
        return pred

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.predict_raw(X), 0.0, None)

    def tree_shap(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact path-dependent TreeSHAP values vectorized across rows.

        Returns (expected_values [N], shap_values [N, F]) summing exactly to predict_raw(X).
        """
        X = np.asarray(X, dtype=np.float64)
        N, F = X.shape
        phi = np.zeros((N, F), dtype=np.float64)

        def extend_batch(m_feat, m_zero, m_one, m_w, pz, po_vec, f_idx):
            depth = len(m_feat)
            n_w = np.zeros((N, depth + 1), dtype=np.float64)
            n_w[:, :depth] = m_w
            for i in range(depth - 1, -1, -1):
                n_w[:, i + 1] += po_vec * n_w[:, i] * ((i + 1) / (depth + 1))
                n_w[:, i] = pz * n_w[:, i] * ((depth - i) / (depth + 1))
            return m_feat + [f_idx], m_zero + [pz], m_one + [po_vec], n_w

        def unwind_batch(m_feat, m_zero, m_one, m_w, idx):
            depth = len(m_feat) - 1
            pz_old = m_zero[idx]
            po_old = m_one[idx]
            w_unw = np.zeros((N, depth), dtype=np.float64)
            nz = po_old != 0.0
            if np.any(nz):
                rem = m_w[nz, depth].copy()
                po_nz = po_old[nz]
                for i in range(depth - 1, -1, -1):
                    tmp = m_w[nz, i]
                    w_unw[nz, i] = rem * ((depth + 1) / ((i + 1) * po_nz))
                    rem = tmp - w_unw[nz, i] * pz_old * ((depth - i) / (depth + 1))
            z = ~nz
            if np.any(z):
                for i in range(depth - 1, -1, -1):
                    w_unw[z, i] = (m_w[z, i] * (depth + 1)) / (pz_old * (depth - i))
            return (
                m_feat[:idx] + m_feat[idx + 1 :],
                m_zero[:idx] + m_zero[idx + 1 :],
                m_one[:idx] + m_one[idx + 1 :],
                w_unw,
            )

        def rec(node, m_feat, m_zero, m_one, m_w, pz, po_vec, pf):
            if pf >= 0:
                if pf in m_feat:
                    idx = m_feat.index(pf)
                    pz_old = m_zero[idx]
                    po_old = m_one[idx]
                    m_feat, m_zero, m_one, m_w = unwind_batch(m_feat, m_zero, m_one, m_w, idx)
                    pz = pz * pz_old
                    po_vec = po_vec * po_old
                m_feat, m_zero, m_one, m_w = extend_batch(m_feat, m_zero, m_one, m_w, pz, po_vec, pf)

            if node["leaf"]:
                v = node["value"] * self.learning_rate
                d = len(m_feat) - 1
                for idx in range(1, len(m_feat)):
                    f = m_feat[idx]
                    pz_i = m_zero[idx]
                    po_i = m_one[idx]
                    w_sum = np.zeros(N, dtype=np.float64)
                    nz = po_i != 0.0
                    if np.any(nz):
                        rem = m_w[nz, d].copy()
                        po_nz = po_i[nz]
                        for j in range(d - 1, -1, -1):
                            wj = rem * ((d + 1) / ((j + 1) * po_nz))
                            w_sum[nz] += wj
                            rem = m_w[nz, j] - wj * pz_i * ((d - j) / (d + 1))
                    z = ~nz
                    if np.any(z):
                        for j in range(d - 1, -1, -1):
                            w_sum[z] += (m_w[z, j] * (d + 1)) / (pz_i * (d - j))
                    phi[:, f] += w_sum * (po_i - pz_i) * v
            else:
                f = node["feat"]
                go_left = (X[:, f] <= node["thresh"]).astype(np.float64)
                go_right = 1.0 - go_left
                rec(node["left"], m_feat, m_zero, m_one, m_w, node["left"]["n"] / node["n"], go_left, f)
                rec(node["right"], m_feat, m_zero, m_one, m_w, node["right"]["n"] / node["n"], go_right, f)

        def tree_exp(nd: dict) -> float:
            if nd["leaf"]:
                return nd["value"] * self.learning_rate
            return (nd["left"]["n"] * tree_exp(nd["left"]) + nd["right"]["n"] * tree_exp(nd["right"])) / nd["n"]

        base_sum = self.base_score_
        ones = np.ones(N, dtype=np.float64)
        zeros = np.zeros(N, dtype=np.float64)
        m_w0 = np.ones((N, 1), dtype=np.float64)
        for tree in self.trees_:
            base_sum += tree_exp(tree)
            rec(tree, [-1], [0.0], [zeros], m_w0, 1.0, ones, -1)
        return np.full(N, base_sum, dtype=np.float64), phi
