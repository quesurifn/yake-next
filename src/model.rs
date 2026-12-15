use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::features::{BASE_FEATURE_DIM, HTML_FEATURE_DIM};
use crate::types::{SourceType, YakeNextError};

/// Sigmoid helper bounded safely away from 0/1 overflow.
pub fn sigmoid(x: f64) -> f64 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

pub fn logit(p: f64) -> f64 {
    let pc = p.clamp(1e-7, 1.0 - 1e-7);
    (pc / (1.0 - pc)).ln()
}

// ============================================================================
// Pure-Rust Second-Order Newton-Step GBDT (XGBoost / LightGBM style log-loss)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeNode {
    pub is_leaf: bool,
    pub feature_idx: usize,
    pub threshold: f64,
    pub left: usize,
    pub right: usize,
    pub leaf_value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionTree {
    pub nodes: Vec<TreeNode>,
}

impl DecisionTree {
    pub fn predict(&self, features: &[f64]) -> f64 {
        let mut idx = 0usize;
        while idx < self.nodes.len() {
            let node = &self.nodes[idx];
            if node.is_leaf {
                return node.leaf_value;
            }
            let val = features.get(node.feature_idx).copied().unwrap_or(0.0);
            idx = if val <= node.threshold {
                node.left
            } else {
                node.right
            };
        }
        0.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtConfig {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub l2_reg: f64,
    #[serde(default = "default_l1_reg")]
    pub l1_reg: f64,
    pub min_child_hessian: f64,
    pub min_split_gain: f64,
    pub max_bins: usize,
    /// Positive-class loss weight (like XGBoost `scale_pos_weight`) to handle
    /// low base rates (~3–8% gold keyphrases among all n-gram candidates).
    /// Post-hoc calibration recovers true unbiased `[0, 1]` probabilities afterward.
    pub scale_pos_weight: f64,
    /// Row subsampling fraction per tree in `(0.0, 1.0]` for variance reduction.
    #[serde(default = "default_subsample")]
    pub subsample: f64,
    /// Feature subsampling fraction per tree in `(0.0, 1.0]` (colsample_bytree).
    #[serde(default = "default_colsample")]
    pub colsample_bytree: f64,
    /// Stop boosting if validation log-loss doesn't improve for this many rounds (0 = disabled).
    #[serde(default = "default_early_stopping")]
    pub early_stopping_rounds: usize,
    /// Deterministic PRNG seed for row/column subsampling.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_l1_reg() -> f64 {
    0.1
}
fn default_subsample() -> f64 {
    0.8
}
fn default_colsample() -> f64 {
    0.8
}
fn default_early_stopping() -> usize {
    15
}
fn default_seed() -> u64 {
    42
}

impl Default for GbdtConfig {
    fn default() -> Self {
        Self {
            n_estimators: 120,
            learning_rate: 0.08,
            max_depth: 4,
            l2_reg: 3.0,
            l1_reg: 0.1,
            min_child_hessian: 1.0,
            min_split_gain: 0.05,
            max_bins: 32,
            scale_pos_weight: 4.0,
            subsample: 0.8,
            colsample_bytree: 0.8,
            early_stopping_rounds: 15,
            seed: 42,
        }
    }
}

/// Summary diagnostics returned by [`GbdtModel::fit_with_validation`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GbdtFitSummary {
    pub trees_built: usize,
    pub best_iteration: usize,
    pub final_train_logloss: f64,
    pub best_val_logloss: Option<f64>,
    pub feature_importances: Vec<f64>,
}

/// Pointwise Histogram Gradient Boosted Decision Tree trained with exact binary
/// cross-entropy second-order Newton updates (`g = p - y`, `h = p(1 - p)`).
///
/// Uses a pre-binned column-major `u8` feature matrix (`O(N * D + B * D)` per node),
/// L1+L2 leaf regularization, deterministic row/column subsampling, validation early
/// stopping, and normalized split-gain feature importances.
///
/// Crucially supports `init_margins` so the optional HTML structure refiner
/// `Δ_html` boosts directly on top of the base text model's log-odds `z_base`!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtModel {
    pub base_margin: f64,
    pub learning_rate: f64,
    pub trees: Vec<DecisionTree>,
    pub feature_dim: usize,
    #[serde(default)]
    pub feature_importances: Vec<f64>,
}

/// Column-major pre-binned dataset (`u8` bin index per row per feature) for fast histogram splits.
struct BinnedDataset {
    thresholds: Vec<Vec<f64>>,
    /// `col_bins[feature_idx][row_idx] -> bin in 0..=thresholds[f].len()`
    col_bins: Vec<Vec<u8>>,
}

impl BinnedDataset {
    fn from_rows(x: &[Vec<f64>], max_bins: usize) -> Self {
        let n = x.len();
        let dim = x.first().map(|r| r.len()).unwrap_or(0);
        let eff_bins = max_bins.clamp(2, 254);

        let thresholds: Vec<Vec<f64>> = (0..dim)
            .map(|f| compute_quantile_thresholds(x, f, eff_bins))
            .collect();

        let mut col_bins = Vec::with_capacity(dim);
        for f in 0..dim {
            let ths = &thresholds[f];
            let mut col = Vec::with_capacity(n);
            for row in x {
                let v = row[f];
                // partition_point gives index of first threshold >= v; we want `v <= th` -> bin `b`
                let b = if ths.is_empty() || !v.is_finite() {
                    0u8
                } else {
                    ths.partition_point(|&th| v > th) as u8
                };
                col.push(b);
            }
            col_bins.push(col);
        }

        Self {
            thresholds,
            col_bins,
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

#[inline]
fn soft_threshold(g: f64, l1: f64) -> f64 {
    if g > l1 {
        g - l1
    } else if g < -l1 {
        g + l1
    } else {
        0.0
    }
}

impl GbdtModel {
    /// Fit a binary log-loss histogram GBDT from scratch (or initialized from `init_margins`
    /// when training a residual refiner).
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        init_margins: Option<&[f64]>,
        cfg: &GbdtConfig,
    ) -> Result<Self, YakeNextError> {
        let (model, _) = Self::fit_with_validation(x, y, init_margins, None, cfg)?;
        Ok(model)
    }

    /// Fit a histogram GBDT with optional held-out validation early stopping and full fit diagnostics.
    pub fn fit_with_validation(
        x: &[Vec<f64>],
        y: &[f64],
        init_margins: Option<&[f64]>,
        val: Option<(&[Vec<f64>], &[f64], Option<&[f64]>)>,
        cfg: &GbdtConfig,
    ) -> Result<(Self, GbdtFitSummary), YakeNextError> {
        let n = x.len();
        if n == 0 || n != y.len() {
            return Err(YakeNextError::Training(
                "empty or mismatched training dataset".into(),
            ));
        }
        let dim = x[0].len();

        let (base_margin, mut margins) = match init_margins {
            Some(init) if init.len() == n => (0.0, init.to_vec()),
            Some(_) => {
                return Err(YakeNextError::Training(
                    "init_margins length mismatch".into(),
                ))
            }
            None => {
                let pos_rate = (y.iter().sum::<f64>() / n as f64).clamp(1e-4, 1.0 - 1e-4);
                let bm = logit(pos_rate);
                (bm, vec![bm; n])
            }
        };

        let mut val_margins: Option<Vec<f64>> = val.map(|(vx, _, v_init)| match v_init {
            Some(vi) if vi.len() == vx.len() => vi.to_vec(),
            _ => vec![base_margin; vx.len()],
        });

        let binned = BinnedDataset::from_rows(x, cfg.max_bins);
        let mut trees = Vec::with_capacity(cfg.n_estimators);
        let mut feature_gains = vec![0.0f64; dim];
        let mut rng = XorShift64::new(cfg.seed);
        let pos_w = cfg.scale_pos_weight.max(1.0);
        let subsample = cfg.subsample.clamp(0.1, 1.0);
        let colsample = cfg.colsample_bytree.clamp(0.1, 1.0);

        let mut best_val_loss = f64::INFINITY;
        let mut best_iter = 0usize;
        let mut rounds_without_improvement = 0usize;

        let mut grad = vec![0.0f64; n];
        let mut hess = vec![0.0f64; n];

        for round in 0..cfg.n_estimators {
            for i in 0..n {
                let p = sigmoid(margins[i]);
                let w = if y[i] > 0.5 { pos_w } else { 1.0 };
                grad[i] = w * (p - y[i]);
                hess[i] = w * (p * (1.0 - p)).max(1e-6);
            }

            // Deterministic row subsampling (always keep all rows on tiny datasets < 80 rows)
            let row_indices: Vec<usize> = if subsample >= 0.999 || n < 80 {
                (0..n).collect()
            } else {
                let mut idx = Vec::with_capacity(((n as f64) * subsample) as usize + 16);
                for i in 0..n {
                    if rng.next_f64() < subsample {
                        idx.push(i);
                    }
                }
                if idx.len() < 8 {
                    (0..n).collect()
                } else {
                    idx
                }
            };

            // Deterministic column subsampling
            let feat_indices: Vec<usize> = if colsample >= 0.999 || dim <= 4 {
                (0..dim).collect()
            } else {
                let mut fidx = Vec::with_capacity(dim);
                for f in 0..dim {
                    if rng.next_f64() < colsample {
                        fidx.push(f);
                    }
                }
                if fidx.is_empty() {
                    (0..dim).collect()
                } else {
                    fidx
                }
            };

            let mut tree_gains = vec![0.0f64; dim];
            let tree = build_histogram_tree(
                &binned,
                &grad,
                &hess,
                &row_indices,
                &feat_indices,
                cfg,
                &mut tree_gains,
            );

            if tree.nodes.len() == 1 && tree.nodes[0].leaf_value.abs() < 1e-6 {
                break;
            }

            // Update train margins (using fast binned traversal)
            for i in 0..n {
                margins[i] += cfg.learning_rate * predict_binned(&tree, &binned, i);
            }

            for f in 0..dim {
                feature_gains[f] += tree_gains[f];
            }
            trees.push(tree);

            // Validation early stopping check weighted consistently with `scale_pos_weight`
            // so class-weighted training never triggers premature early stopping due to prior shift.
            if let (Some((vx, vy, _)), Some(ref mut vm)) = (val, &mut val_margins) {
                let last_tree = trees.last().unwrap();
                let mut v_loss = 0.0;
                let mut v_weight = 0.0;
                for j in 0..vx.len() {
                    vm[j] += cfg.learning_rate * last_tree.predict(&vx[j]);
                    let p = sigmoid(vm[j]).clamp(1e-7, 1.0 - 1e-7);
                    let w = if vy[j] > 0.5 { pos_w } else { 1.0 };
                    v_loss -= w * (vy[j] * p.ln() + (1.0 - vy[j]) * (1.0 - p).ln());
                    v_weight += w;
                }
                if v_weight > 0.0 {
                    v_loss /= v_weight;
                    if v_loss + 1e-5 < best_val_loss {
                        best_val_loss = v_loss;
                        best_iter = round + 1;
                        rounds_without_improvement = 0;
                    } else {
                        rounds_without_improvement += 1;
                        if cfg.early_stopping_rounds > 0
                            && rounds_without_improvement >= cfg.early_stopping_rounds
                        {
                            break;
                        }
                    }
                }
            } else {
                best_iter = round + 1;
            }
        }

        // Truncate to best validation iteration if early stopping ran
        if val.is_some() && best_iter > 0 && best_iter < trees.len() {
            trees.truncate(best_iter);
        }

        // Normalize feature importances to sum to 1.0
        let total_gain: f64 = feature_gains.iter().sum();
        let feature_importances: Vec<f64> = if total_gain > 1e-12 {
            feature_gains.into_iter().map(|g| g / total_gain).collect()
        } else {
            vec![0.0; dim]
        };

        // Compute final train unweighted log-loss
        let final_train_logloss = if n > 0 {
            -margins
                .iter()
                .zip(y.iter())
                .map(|(&m, &yi)| {
                    let p = sigmoid(m).clamp(1e-7, 1.0 - 1e-7);
                    yi * p.ln() + (1.0 - yi) * (1.0 - p).ln()
                })
                .sum::<f64>()
                / n as f64
        } else {
            0.0
        };

        let summary = GbdtFitSummary {
            trees_built: trees.len(),
            best_iteration: best_iter.max(trees.len()),
            final_train_logloss,
            best_val_logloss: if best_val_loss.is_finite() {
                Some(best_val_loss)
            } else {
                None
            },
            feature_importances: feature_importances.clone(),
        };

        Ok((
            Self {
                base_margin,
                learning_rate: cfg.learning_rate,
                trees,
                feature_dim: dim,
                feature_importances,
            },
            summary,
        ))
    }

    /// Predict raw additive log-odds margin (for residual models, `base_margin` is 0.0).
    pub fn predict_margin(&self, features: &[f64]) -> f64 {
        let mut m = self.base_margin;
        for tree in &self.trees {
            m += self.learning_rate * tree.predict(features);
        }
        m
    }
}

fn predict_binned(tree: &DecisionTree, binned: &BinnedDataset, row_idx: usize) -> f64 {
    let mut idx = 0usize;
    while idx < tree.nodes.len() {
        let node = &tree.nodes[idx];
        if node.is_leaf {
            return node.leaf_value;
        }
        let ths = &binned.thresholds[node.feature_idx];
        let b = binned.col_bins[node.feature_idx][row_idx] as usize;
        // Bin `b` satisfies `x <= ths[b]` (for b < ths.len()) and `x > ths[b-1]` (for b > 0)
        // Comparing threshold directly via bin index is exact because splits occur at `ths[split_bin]`
        let goes_left = if b < ths.len() {
            ths[b] <= node.threshold + 1e-12
        } else {
            false
        };
        idx = if goes_left { node.left } else { node.right };
    }
    0.0
}

fn compute_quantile_thresholds(x: &[Vec<f64>], feature_idx: usize, max_bins: usize) -> Vec<f64> {
    let mut vals: Vec<f64> = x
        .iter()
        .map(|row| row[feature_idx])
        .filter(|v| v.is_finite())
        .collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    vals.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    if vals.len() <= 1 {
        return Vec::new();
    }
    if vals.len() <= max_bins + 1 {
        return vals.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    }
    let mut out = Vec::with_capacity(max_bins);
    for b in 1..=max_bins {
        let pos = (b * (vals.len() - 1)) / (max_bins + 1);
        out.push(0.5 * (vals[pos] + vals[pos + 1]));
    }
    out.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    out
}

fn build_histogram_tree(
    binned: &BinnedDataset,
    grad: &[f64],
    hess: &[f64],
    indices: &[usize],
    feat_indices: &[usize],
    cfg: &GbdtConfig,
    feature_gains: &mut [f64],
) -> DecisionTree {
    let mut nodes = Vec::new();
    build_histogram_node(
        binned,
        grad,
        hess,
        indices,
        feat_indices,
        cfg,
        0,
        &mut nodes,
        feature_gains,
    );
    DecisionTree { nodes }
}

#[allow(clippy::too_many_arguments)]
fn build_histogram_node(
    binned: &BinnedDataset,
    grad: &[f64],
    hess: &[f64],
    indices: &[usize],
    feat_indices: &[usize],
    cfg: &GbdtConfig,
    depth: usize,
    nodes: &mut Vec<TreeNode>,
    feature_gains: &mut [f64],
) -> usize {
    let sum_g: f64 = indices.iter().map(|&i| grad[i]).sum();
    let sum_h: f64 = indices.iter().map(|&i| hess[i]).sum();
    let adj_g = soft_threshold(sum_g, cfg.l1_reg);
    let leaf_val = (-adj_g / (sum_h + cfg.l2_reg)).clamp(-3.0, 3.0);

    let node_id = nodes.len();
    nodes.push(TreeNode {
        is_leaf: true,
        feature_idx: 0,
        threshold: 0.0,
        left: 0,
        right: 0,
        leaf_value: leaf_val,
    });

    if depth >= cfg.max_depth || indices.len() < 4 || sum_h < 2.0 * cfg.min_child_hessian {
        return node_id;
    }

    let parent_score = (adj_g * adj_g) / (sum_h + cfg.l2_reg);
    let mut best_gain = cfg.min_split_gain;
    let mut best_feature = 0usize;
    let mut best_bin = 0usize;
    let mut found = false;

    // Reusable histogram buffers per node (O(N * D + B * D) — ~25x faster than naive scan!)
    let max_b = binned
        .thresholds
        .iter()
        .map(|t| t.len() + 1)
        .max()
        .unwrap_or(1);
    let mut hist_g = vec![0.0f64; max_b];
    let mut hist_h = vec![0.0f64; max_b];
    let mut hist_c = vec![0usize; max_b];

    for &f in feat_indices {
        let ths = &binned.thresholds[f];
        if ths.is_empty() {
            continue;
        }
        let n_bins = ths.len() + 1;
        hist_g[..n_bins].fill(0.0);
        hist_h[..n_bins].fill(0.0);
        hist_c[..n_bins].fill(0);

        let col = &binned.col_bins[f];
        for &i in indices {
            let b = col[i] as usize;
            hist_g[b] += grad[i];
            hist_h[b] += hess[i];
            hist_c[b] += 1;
        }

        let mut gl = 0.0;
        let mut hl = 0.0;
        let mut left_cnt = 0usize;

        for b in 0..ths.len() {
            gl += hist_g[b];
            hl += hist_h[b];
            left_cnt += hist_c[b];
            let right_cnt = indices.len() - left_cnt;
            if left_cnt == 0 || right_cnt == 0 {
                continue;
            }
            let gr = sum_g - gl;
            let hr = sum_h - hl;
            if hl < cfg.min_child_hessian || hr < cfg.min_child_hessian {
                continue;
            }
            let sl = soft_threshold(gl, cfg.l1_reg);
            let sr = soft_threshold(gr, cfg.l1_reg);
            let gain = 0.5
                * ((sl * sl) / (hl + cfg.l2_reg) + (sr * sr) / (hr + cfg.l2_reg) - parent_score);
            if gain > best_gain {
                best_gain = gain;
                best_feature = f;
                best_bin = b;
                found = true;
            }
        }
    }

    if !found {
        return node_id;
    }

    feature_gains[best_feature] += best_gain;
    let best_thresh = binned.thresholds[best_feature][best_bin];
    let col = &binned.col_bins[best_feature];

    let mut left_idx = Vec::with_capacity(indices.len() / 2);
    let mut right_idx = Vec::with_capacity(indices.len() / 2);
    for &i in indices {
        if (col[i] as usize) <= best_bin {
            left_idx.push(i);
        } else {
            right_idx.push(i);
        }
    }

    let left_id = build_histogram_node(
        binned,
        grad,
        hess,
        &left_idx,
        feat_indices,
        cfg,
        depth + 1,
        nodes,
        feature_gains,
    );
    let right_id = build_histogram_node(
        binned,
        grad,
        hess,
        &right_idx,
        feat_indices,
        cfg,
        depth + 1,
        nodes,
        feature_gains,
    );

    nodes[node_id] = TreeNode {
        is_leaf: false,
        feature_idx: best_feature,
        threshold: best_thresh,
        left: left_id,
        right: right_id,
        leaf_value: leaf_val,
    };

    node_id
}

// ============================================================================
// Post-Hoc Probability Calibration (Platt Scaling + PAV Isotonic + Stratified)
// ============================================================================

/// 1D Platt scaling (`sigmoid(a * margin + b)`) fitted via regularized Newton-Raphson.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlattCalibrator {
    pub a: f64,
    pub b: f64,
}

impl Default for PlattCalibrator {
    fn default() -> Self {
        Self { a: 1.0, b: 0.0 }
    }
}

impl PlattCalibrator {
    pub fn fit(margins: &[f64], labels: &[f64]) -> Self {
        if margins.len() < 4 || margins.len() != labels.len() {
            return Self::default();
        }
        // Bayesian target smoothing (Platt 1999) prevents infinite slopes on small cal sets
        let n_pos = labels.iter().filter(|&&y| y > 0.5).count() as f64;
        let n_neg = (labels.len() as f64) - n_pos;
        if n_pos < 1.0 || n_neg < 1.0 {
            return Self::default();
        }
        let t_pos = (n_pos + 1.0) / (n_pos + 2.0);
        let t_neg = 1.0 / (n_neg + 2.0);

        let mut a = 1.0f64;
        let mut b = 0.0f64;
        let reg = 1e-2;

        for _ in 0..30 {
            let mut g_a = reg * (a - 1.0);
            let mut g_b = reg * b;
            let mut h_aa = reg;
            let mut h_bb = reg;
            let mut h_ab = 0.0;

            for (&m, &y) in margins.iter().zip(labels.iter()) {
                let target = if y > 0.5 { t_pos } else { t_neg };
                let p = sigmoid(a * m + b);
                let diff = p - target;
                let w = (p * (1.0 - p)).max(1e-6);
                g_a += diff * m;
                g_b += diff;
                h_aa += w * m * m;
                h_bb += w;
                h_ab += w * m;
            }

            let det = h_aa * h_bb - h_ab * h_ab;
            if det.abs() < 1e-12 {
                break;
            }
            let da = (h_bb * g_a - h_ab * g_b) / det;
            let db = (-h_ab * g_a + h_aa * g_b) / det;
            a = (a - da).clamp(0.15, 5.0);
            b = (b - db).clamp(-6.0, 6.0);
            if da.abs() + db.abs() < 1e-6 {
                break;
            }
        }

        Self { a, b }
    }

    pub fn calibrate(&self, margin: f64) -> f64 {
        sigmoid(self.a * margin + self.b)
    }
}

/// Non-parametric Isotonic Regression calibrator via the exact Pool Adjacent Violators (PAV) algorithm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsotonicCalibrator {
    /// Monotonically non-decreasing `(x_threshold, y_prob)` breakpoints.
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

impl IsotonicCalibrator {
    pub fn fit(margins: &[f64], labels: &[f64]) -> Self {
        let mut pairs: Vec<(f64, f64)> = margins
            .iter()
            .copied()
            .zip(labels.iter().copied())
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Pool Adjacent Violators (PAV): each block stores (x_min, x_max, sum_y, weight)
        let mut blocks: Vec<(f64, f64, f64, f64)> = Vec::new();
        for (x, y) in pairs {
            blocks.push((x, x, y, 1.0));
            while blocks.len() >= 2 {
                let len = blocks.len();
                let prev = blocks[len - 2];
                let curr = blocks[len - 1];
                if prev.2 / prev.3 >= curr.2 / curr.3 {
                    blocks.pop();
                    let last = blocks.last_mut().unwrap();
                    last.1 = curr.1;
                    last.2 += curr.2;
                    last.3 += curr.3;
                } else {
                    break;
                }
            }
        }

        let mut xs = Vec::with_capacity(blocks.len());
        let mut ys = Vec::with_capacity(blocks.len());
        for (xmin, xmax, sy, w) in blocks {
            xs.push(0.5 * (xmin + xmax));
            ys.push((sy / w).clamp(0.01, 0.99));
        }
        Self { xs, ys }
    }

    pub fn calibrate(&self, margin: f64) -> f64 {
        if self.xs.is_empty() {
            return sigmoid(margin);
        }
        if margin <= self.xs[0] {
            return self.ys[0];
        }
        let last = self.xs.len() - 1;
        if margin >= self.xs[last] {
            return self.ys[last];
        }
        let pos = self.xs.partition_point(|&x| x < margin);
        let x0 = self.xs[pos - 1];
        let x1 = self.xs[pos];
        let y0 = self.ys[pos - 1];
        let y1 = self.ys[pos];
        let t = if (x1 - x0).abs() < 1e-12 {
            0.5
        } else {
            (margin - x0) / (x1 - x0)
        };
        (y0 + t * (y1 - y0)).clamp(0.0, 1.0)
    }
}

/// Calibration mode selection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum CalibrationMethod {
    Platt,
    Isotonic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Calibrator {
    Platt(PlattCalibrator),
    Isotonic(IsotonicCalibrator),
}

impl Default for Calibrator {
    fn default() -> Self {
        Calibrator::Platt(PlattCalibrator::default())
    }
}

impl Calibrator {
    pub fn fit(margins: &[f64], labels: &[f64], method: CalibrationMethod) -> Self {
        match method {
            CalibrationMethod::Platt => Calibrator::Platt(PlattCalibrator::fit(margins, labels)),
            CalibrationMethod::Isotonic => {
                // Blend isotonic only when enough calibration samples exist; else Platt avoids overfitting
                if margins.len() >= 150 {
                    Calibrator::Isotonic(IsotonicCalibrator::fit(margins, labels))
                } else {
                    Calibrator::Platt(PlattCalibrator::fit(margins, labels))
                }
            }
        }
    }

    pub fn calibrate(&self, margin: f64) -> f64 {
        match self {
            Calibrator::Platt(p) => p.calibrate(margin),
            Calibrator::Isotonic(iso) => iso.calibrate(margin),
        }
    }
}

/// Stratified calibrator maintaining separate probability calibrations for
/// `(SourceType, has_html_structure)` with fallback to global `base` / `html`
/// calibrators when a source slice has fewer than `min_slice_samples`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StratifiedCalibrator {
    pub global_base: Calibrator,
    pub global_html: Calibrator,
    pub per_source: HashMap<String, Calibrator>,
    /// Optional prior-odds shift if training negatives were downsampled by rate `r` (`ln(r)`).
    pub prior_odds_correction: f64,
}

impl StratifiedCalibrator {
    pub fn fit(
        margins: &[f64],
        labels: &[f64],
        sources: &[SourceType],
        has_html: &[bool],
        method: CalibrationMethod,
        min_slice_samples: usize,
    ) -> Self {
        let mut base_m = Vec::new();
        let mut base_y = Vec::new();
        let mut html_m = Vec::new();
        let mut html_y = Vec::new();
        let mut slices: HashMap<String, (Vec<f64>, Vec<f64>)> = HashMap::new();

        for i in 0..margins.len() {
            if has_html[i] {
                html_m.push(margins[i]);
                html_y.push(labels[i]);
            } else {
                base_m.push(margins[i]);
                base_y.push(labels[i]);
            }
            let key = slice_key(sources[i], has_html[i]);
            let entry = slices.entry(key).or_default();
            entry.0.push(margins[i]);
            entry.1.push(labels[i]);
        }

        let global_all = Calibrator::fit(margins, labels, method);
        let global_base = if base_m.len() >= 20 {
            Calibrator::fit(&base_m, &base_y, method)
        } else {
            global_all.clone()
        };
        let global_html = if html_m.len() >= 20 {
            Calibrator::fit(&html_m, &html_y, method)
        } else {
            global_all
        };

        let mut per_source = HashMap::new();
        for (key, (sm, sy)) in slices {
            let pos = sy.iter().filter(|&&y| y > 0.5).count();
            if sm.len() >= min_slice_samples && pos >= 4 && (sm.len() - pos) >= 4 {
                per_source.insert(key, Calibrator::fit(&sm, &sy, method));
            }
        }

        Self {
            global_base,
            global_html,
            per_source,
            prior_odds_correction: 0.0,
        }
    }

    pub fn calibrate(&self, raw_margin: f64, source: SourceType, has_html: bool) -> f64 {
        let adjusted = raw_margin + self.prior_odds_correction;
        let key = slice_key(source, has_html);
        if let Some(cal) = self.per_source.get(&key) {
            return cal.calibrate(adjusted);
        }
        if has_html {
            self.global_html.calibrate(adjusted)
        } else {
            self.global_base.calibrate(adjusted)
        }
    }
}

fn slice_key(source: SourceType, has_html: bool) -> String {
    format!("{}:{}", source.as_str(), if has_html { "html" } else { "text" })
}

// ============================================================================
// Pure-Rust L2-Regularized Pointwise Logistic Regression (with init_margins)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticConfig {
    pub l2_reg: f64,
    pub max_iters: usize,
    pub learning_rate: f64,
    pub scale_pos_weight: f64,
}

impl Default for LogisticConfig {
    fn default() -> Self {
        Self {
            l2_reg: 8.0,
            max_iters: 250,
            learning_rate: 0.12,
            scale_pos_weight: 5.0,
        }
    }
}

/// Standardized L2-regularized pointwise logistic regression model.
///
/// Excels in small-to-medium labeled datasets (20–500 docs) and cross-lingual
/// zero-shot transfer because smooth linear weights avoid tree overfitting on
/// corpus-size or script-specific thresholds. Supports `init_margins` so the
/// additive HTML residual refiner `Δ_html` learns strictly on top of `z_base`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogisticModel {
    pub bias: f64,
    pub weights: Vec<f64>,
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

impl LogisticModel {
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        init_margins: Option<&[f64]>,
        cfg: &LogisticConfig,
    ) -> Result<Self, YakeNextError> {
        let n = x.len();
        if n == 0 || n != y.len() {
            return Err(YakeNextError::Training(
                "empty or mismatched training dataset".into(),
            ));
        }
        let dim = x[0].len();
        if let Some(init) = init_margins {
            if init.len() != n {
                return Err(YakeNextError::Training(
                    "init_margins length mismatch".into(),
                ));
            }
        }

        // Compute per-feature z-score standardization parameters
        let mut means = vec![0.0f64; dim];
        let mut stds = vec![1.0f64; dim];
        for f in 0..dim {
            let m = x.iter().map(|r| r[f]).sum::<f64>() / n as f64;
            let var = x.iter().map(|r| (r[f] - m).powi(2)).sum::<f64>() / n as f64;
            means[f] = m;
            stds[f] = var.sqrt().max(1e-3);
        }

        let x_std: Vec<Vec<f64>> = x
            .iter()
            .map(|r| {
                (0..dim)
                    .map(|f| ((r[f] - means[f]) / stds[f]).clamp(-5.0, 5.0))
                    .collect()
            })
            .collect();

        let mut bias = if init_margins.is_some() { 0.0 } else { -1.5 };
        let mut weights = vec![0.0f64; dim];
        let pos_w = cfg.scale_pos_weight.max(1.0);
        let inv_n = 1.0 / n as f64;

        // Adam-like / diagonally-preconditioned Newton steps for fast, stable convergence
        let mut v_w = vec![0.0f64; dim];
        let mut v_b = 0.0f64;

        for _ in 0..cfg.max_iters {
            let mut g_b = 0.0f64;
            let mut g_w = vec![0.0f64; dim];
            let mut h_b = 1e-4f64;
            let mut h_w = vec![cfg.l2_reg * inv_n + 1e-4; dim];

            for i in 0..n {
                let mut z = init_margins.map(|m| m[i]).unwrap_or(0.0) + bias;
                for f in 0..dim {
                    z += weights[f] * x_std[i][f];
                }
                let p = sigmoid(z);
                let w_sample = if y[i] > 0.5 { pos_w } else { 1.0 };
                let diff = w_sample * (p - y[i]) * inv_n;
                let hess = w_sample * (p * (1.0 - p)).max(1e-6) * inv_n;
                g_b += diff;
                h_b += hess;
                for f in 0..dim {
                    let xf = x_std[i][f];
                    g_w[f] += diff * xf;
                    h_w[f] += hess * xf * xf;
                }
            }

            // L2 regularization on weights (never on bias)
            for f in 0..dim {
                g_w[f] += (cfg.l2_reg * inv_n) * weights[f];
            }

            // Damped diagonal Newton update with momentum
            let step_b = (g_b / h_b).clamp(-1.0, 1.0);
            v_b = 0.5 * v_b + cfg.learning_rate * step_b;
            bias = (bias - v_b).clamp(-8.0, 8.0);

            let mut max_delta = v_b.abs();
            for f in 0..dim {
                let step_w = (g_w[f] / h_w[f]).clamp(-1.0, 1.0);
                v_w[f] = 0.5 * v_w[f] + cfg.learning_rate * step_w;
                weights[f] = (weights[f] - v_w[f]).clamp(-4.0, 4.0);
                if v_w[f].abs() > max_delta {
                    max_delta = v_w[f].abs();
                }
            }
            if max_delta < 1e-5 {
                break;
            }
        }

        Ok(Self {
            bias,
            weights,
            means,
            stds,
        })
    }

    pub fn predict_margin(&self, features: &[f64]) -> f64 {
        let mut z = self.bias;
        for f in 0..self.weights.len().min(features.len()) {
            let xf = ((features[f] - self.means[f]) / self.stds[f]).clamp(-5.0, 5.0);
            z += self.weights[f] * xf;
        }
        z
    }
}

// ============================================================================
// Complete Two-Stage Residual Model: Base Text Scorer + Optional HTML Refiner
// ============================================================================

/// Scorer backend:
/// - `ZeroShotPrior`: calibrated linear prior (works out of the box with zero labels).
/// - `TrainedResidualLogistic`: L2-regularized pointwise logistic base + additive `Δ_html`
///   refiner (best for small/medium labeled datasets & cross-lingual zero-shot transfer).
/// - `TrainedResidualGbdt`: pointwise Newton-step GBDT base + additive `Δ_html` refiner
///   (best for large labeled corpora with non-linear feature interactions).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RankerBackend {
    ZeroShotPrior {
        base_bias: f64,
        base_weights: Vec<f64>,
        html_weights: Vec<f64>,
    },
    TrainedResidualLogistic {
        base_lr: LogisticModel,
        html_refiner: Option<LogisticModel>,
    },
    TrainedResidualGbdt {
        base_gbdt: GbdtModel,
        html_refiner: Option<GbdtModel>,
    },
}

/// Complete calibrated keyphrase ranker producing cross-document `[0, 1]` probabilities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedRanker {
    pub backend: RankerBackend,
    pub calibrator: StratifiedCalibrator,
}

impl Default for CalibratedRanker {
    fn default() -> Self {
        Self::zero_shot_default()
    }
}

impl CalibratedRanker {
    /// Principled zero-shot linear model so the extractor works immediately out of the box
    /// (and serves as a transparent ablation baseline vs the trained GBDT).
    pub fn zero_shot_default() -> Self {
        // Properly scaled, length-unbiased zero-shot weights:
        // Zero artificial ngram_len bonus; relies on syntactic NP quality (`propn_ratio`,
        // `is_maximal_np`, `independent_tf_ratio`), sentence spread, frequency-discounted PMI,
        // C-value, corpus RIDF, and embeddings!
        let mut bw = vec![0.0f64; BASE_FEATURE_DIM];
        bw[0] = 1.05;  // tf_norm
        bw[1] = 0.30;  // rel_zscore_tf (YAKE retained)
        bw[2] = 1.10;  // sentence_spread (YAKE T_DifSentence retained, works on 1-paragraph docs!)
        bw[3] = 0.45;  // local_context_focus (YAKE T_Rel retained)
        bw[4] = 0.02;  // left_branching_entropy (gentle, no longer rewards stopwords!)
        bw[5] = 0.02;  // right_branching_entropy
        bw[6] = 0.45;  // independent_tf_ratio (favors standalone terms over clipped fragments!)
        bw[7] = 0.38;  // c_value (length-balanced nested termhood)
        bw[8] = 0.25;  // in_doc_pmi (frequency-discounted; 0.0 for hapax tf==1!)
        bw[9] = 0.30;  // cooccurrence_pagerank
        bw[10] = 0.45; // lead_body_corroborated (unstructured heading analog)
        bw[11] = 0.55; // propn_ratio (real POS proper-noun signal!)
        bw[12] = 0.40; // is_technical
        bw[13] = 0.25; // script_gated_casing (0 on caseless/German)
        bw[14] = 0.26; // source_idf
        bw[15] = 0.42; // ridf (bursty domain terms vs Poisson stopwords)
        bw[16] = 0.18; // source_specificity
        bw[17] = 0.10; // corpus_pmi
        bw[18] = -3.60; // effective_stopword_score (corpus + single-doc fallback guard)
        bw[19] = 0.00; // corpus_confidence
        bw[20] = 0.95; // sim_doc
        bw[21] = 0.55; // max_section_sim
        bw[22] = 0.20; // mean_section_sim
        bw[23] = 1.25; // mde_masked_shift (MDERank shift)
        bw[24] = 0.25; // centroid_distance (semantic IDF)
        bw[25] = 0.22; // rel_zscore_sim
        bw[26] = 0.12; // doc_len_log
        bw[27] = 0.12; // lexical_entropy
        bw[28] = 0.18; // lang_confidence
        bw[29] = 0.35; // is_maximal_np (prefers complete syntactic NPs over awkward fragments)

        // Indices align strictly with HTML_FEATURE_NAMES (15 features)
        let mut hw = vec![0.0f64; HTML_FEATURE_DIM];
        hw[0] = 0.0;   // base_margin (added directly)
        hw[1] = 0.25;  // in_title
        hw[2] = 0.15;  // in_meta_desc
        hw[3] = 0.30;  // in_h1
        hw[4] = 0.15;  // in_h2
        hw[5] = 0.10;  // in_h3
        hw[6] = 0.35;  // in_emphasis (<strong>/<code>)
        hw[7] = 0.18;  // in_anchor (<a>)
        hw[8] = 0.75;  // heading_body_corroborated (kills clickbait titles!)
        hw[9] = 0.45;  // section_heading_aligned (subtopic signal!)
        hw[10] = 0.38; // heading_ridf_interaction (kills generic "Overview"/"FAQ" headings!)
        hw[11] = 0.40; // sim_title_h1
        hw[12] = 0.35; // heading_body_sim
        hw[13] = -0.75; // boilerplate_ratio (abstention on chrome-heavy junk pages!)
        hw[14] = 0.0;  // source_type_id

        Self {
            backend: RankerBackend::ZeroShotPrior {
                base_bias: -5.40,
                base_weights: bw,
                html_weights: hw,
            },
            calibrator: StratifiedCalibrator::default(),
        }
    }

    /// Score using ONLY the base text algorithm (works identically on plain text & HTML).
    pub fn predict_base_margin(&self, base_features: &[f64; BASE_FEATURE_DIM]) -> f64 {
        match &self.backend {
            RankerBackend::ZeroShotPrior {
                base_bias,
                base_weights,
                ..
            } => {
                let mut z = *base_bias;
                for (w, &x) in base_weights.iter().zip(base_features.iter()) {
                    z += w * x;
                }
                z
            }
            RankerBackend::TrainedResidualLogistic { base_lr, .. } => {
                base_lr.predict_margin(base_features)
            }
            RankerBackend::TrainedResidualGbdt { base_gbdt, .. } => {
                base_gbdt.predict_margin(base_features)
            }
        }
    }

    /// Score with optional additive HTML structure refinement (`z = z_base + I[has_html] * Δ_html`)
    /// and return `(calibrated_prob_0_to_1, raw_margin)`.
    pub fn predict_score(
        &self,
        base_features: &[f64; BASE_FEATURE_DIM],
        html_features: &[f64; HTML_FEATURE_DIM],
        has_structure: bool,
        source_type: SourceType,
        use_html_refiner: bool,
    ) -> (f64, f64) {
        let base_margin = self.predict_base_margin(base_features);

        let apply_html = has_structure && use_html_refiner;
        let final_margin = if !apply_html {
            base_margin
        } else {
            let mut h_feat = *html_features;
            h_feat[0] = base_margin;
            let delta = match &self.backend {
                RankerBackend::ZeroShotPrior { html_weights, .. } => {
                    let mut d = 0.0;
                    for (i, (&w, &x)) in html_weights.iter().zip(h_feat.iter()).enumerate() {
                        if i > 0 {
                            d += w * x;
                        }
                    }
                    d
                }
                RankerBackend::TrainedResidualLogistic { html_refiner, .. } => html_refiner
                    .as_ref()
                    .map(|m| m.predict_margin(&h_feat))
                    .unwrap_or(0.0),
                RankerBackend::TrainedResidualGbdt { html_refiner, .. } => html_refiner
                    .as_ref()
                    .map(|m| m.predict_margin(&h_feat))
                    .unwrap_or(0.0),
            };
            base_margin + delta
        };

        let prob = self
            .calibrator
            .calibrate(final_margin, source_type, apply_html);
        (prob.clamp(0.0, 1.0), final_margin)
    }

    pub fn to_json(&self) -> Result<String, YakeNextError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn to_json_compact(&self) -> Result<String, YakeNextError> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_json(json: &str) -> Result<Self, YakeNextError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Load the shipped English Histogram GBRT model trained & calibrated on 4,088 real
    /// human-annotated documents across Inspec (Academic), KPTimes (News), and OpenKP (Open Web).
    pub fn pretrained_en() -> Result<Self, YakeNextError> {
        const JSON: &str = include_str!("../models/en_gbrt.json");
        Self::from_json(JSON)
    }
}

// ============================================================================
// Calibration & Ranking Evaluation Metrics
// ============================================================================

/// Expected Calibration Error (ECE) with `n_bins` uniform bins over `[0, 1]`.
pub fn expected_calibration_error(probs: &[f64], labels: &[f64], n_bins: usize) -> f64 {
    if probs.is_empty() || probs.len() != labels.len() {
        return 0.0;
    }
    let bins = n_bins.max(2);
    let mut counts = vec![0usize; bins];
    let mut sum_p = vec![0.0f64; bins];
    let mut sum_y = vec![0.0f64; bins];

    for (&p, &y) in probs.iter().zip(labels.iter()) {
        let b = ((p.clamp(0.0, 0.999999) * bins as f64) as usize).min(bins - 1);
        counts[b] += 1;
        sum_p[b] += p;
        sum_y[b] += y;
    }

    let n = probs.len() as f64;
    let mut ece = 0.0;
    for b in 0..bins {
        if counts[b] > 0 {
            let avg_p = sum_p[b] / counts[b] as f64;
            let avg_y = sum_y[b] / counts[b] as f64;
            ece += (counts[b] as f64 / n) * (avg_p - avg_y).abs();
        }
    }
    ece
}

pub fn brier_score(probs: &[f64], labels: &[f64]) -> f64 {
    if probs.is_empty() || probs.len() != labels.len() {
        return 0.0;
    }
    probs
        .iter()
        .zip(labels.iter())
        .map(|(&p, &y)| (p - y).powi(2))
        .sum::<f64>()
        / probs.len() as f64
}

/// Single bin of a reliability diagram for inspecting cross-document `[0, 1]` calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub lower: f64,
    pub upper: f64,
    pub count: usize,
    pub mean_pred: f64,
    pub empirical_pos_rate: f64,
}

/// Compute `n_bins` reliability diagram bins over `[0, 1]`.
pub fn reliability_bins(probs: &[f64], labels: &[f64], n_bins: usize) -> Vec<ReliabilityBin> {
    let bins = n_bins.max(2);
    let mut counts = vec![0usize; bins];
    let mut sum_p = vec![0.0f64; bins];
    let mut sum_y = vec![0.0f64; bins];

    for (&p, &y) in probs.iter().zip(labels.iter()) {
        let b = ((p.clamp(0.0, 0.999999) * bins as f64) as usize).min(bins - 1);
        counts[b] += 1;
        sum_p[b] += p;
        sum_y[b] += y;
    }

    (0..bins)
        .map(|b| {
            let c = counts[b];
            ReliabilityBin {
                lower: b as f64 / bins as f64,
                upper: (b + 1) as f64 / bins as f64,
                count: c,
                mean_pred: if c > 0 { sum_p[b] / c as f64 } else { 0.0 },
                empirical_pos_rate: if c > 0 { sum_y[b] / c as f64 } else { 0.0 },
            }
        })
        .collect()
}

pub fn binary_log_loss(probs: &[f64], labels: &[f64]) -> f64 {
    if probs.is_empty() || probs.len() != labels.len() {
        return 0.0;
    }
    -probs
        .iter()
        .zip(labels.iter())
        .map(|(&p, &y)| {
            let pc = p.clamp(1e-7, 1.0 - 1e-7);
            y * pc.ln() + (1.0 - y) * (1.0 - pc).ln()
        })
        .sum::<f64>()
        / probs.len() as f64
}
