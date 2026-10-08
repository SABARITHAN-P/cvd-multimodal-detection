import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.fundus_feature_search as fundus_search
from scripts.multimodal_fusion_experiment.fundus_rgb_combined import build_rgb_combined_raw
from scripts.ot_metrics_naive_bayes.aiims_paired.feature_scaling import standardize_and_balance
from scripts.ot_metrics_naive_bayes.full_unpaired_joint_experiment import _cross_product_pool, _load_echo_cohort
from scripts.ot_metrics_naive_bayes.single_value_threshold_experiment import _marginal_error

echo_normal, echo_abnormal = _load_echo_cohort()
train_ids, val_ids, y_train, y_val = fundus_search.load_fold_split(0, 0)
id_to_label = dict(zip(train_ids, y_train))
normal_train_ids = [p for p in train_ids if id_to_label[p] == 0]
abnormal_train_ids = [p for p in train_ids if id_to_label[p] == 1]
X_train, X_val, _ids = build_rgb_combined_raw(train_ids, val_ids, normal_train_ids, abnormal_train_ids)
id_to_row = {p: i for i, p in enumerate(train_ids)}

rng = np.random.RandomState(42)
fundus_normal_matrix = X_train[[id_to_row[p] for p in normal_train_ids]]
fundus_abnormal_matrix = X_train[[id_to_row[p] for p in abnormal_train_ids]]
pool_normal_raw = _cross_product_pool(fundus_normal_matrix, echo_normal, rng)
pool_abnormal_raw = _cross_product_pool(fundus_abnormal_matrix, echo_abnormal, rng)
pool_normal, pool_abnormal = standardize_and_balance(pool_normal_raw, pool_abnormal_raw)

max_entropy = float(np.log(len(pool_normal) * len(pool_abnormal)))
print(f"pool sizes: {len(pool_normal)} normal, {len(pool_abnormal)} abnormal, max_entropy={max_entropy:.4f}")

for reg_m in [5.0, 2.0, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
    result = _marginal_error(pool_normal, pool_abnormal, eps=0.01, reg_m=reg_m)
    pct = 100 * result["plan_entropy"] / max_entropy
    print(f"reg_m={reg_m}: plan_entropy={result['plan_entropy']:.4f} ({pct:.1f}% of max), marginal_error={result['marginal_error']:.6f}")
