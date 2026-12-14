"""Compile models/disease_model.joblib into a compact, vectorized NumPy artifact
(models/disease_model_fast.npz) that loads in <50ms and <30MB peak RAM (vs 435MB for joblib)."""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def pack_rf_forest(rf) -> dict[str, np.ndarray]:
    feat_list: list[int] = []
    left_list: list[int] = []
    right_list: list[int] = []
    leaf_id_list: list[int] = []
    leaf_probs: list[np.ndarray] = []
    roots: list[int] = []
    max_depth = 0

    for est in rf.estimators_:
        t = est.tree_
        roots.append(len(feat_list))

        def visit(node_id: int, depth: int) -> int:
            nonlocal max_depth
            if depth > max_depth:
                max_depth = depth
            my_idx = len(feat_list)
            feat_list.append(0)
            left_list.append(my_idx)
            right_list.append(my_idx)
            leaf_id_list.append(0)

            if t.children_left[node_id] < 0:
                vals = t.value[node_id, 0].astype(np.float64)
                s = vals.sum()
                probs = (vals / s) if s > 0 else vals
                leaf_id = len(leaf_probs)
                leaf_probs.append(probs.astype(np.float32))
                leaf_id_list[my_idx] = leaf_id
                return my_idx

            assert 0.0 <= t.threshold[node_id] < 1.0
            feat_list[my_idx] = int(t.feature[node_id])
            l_idx = visit(int(t.children_left[node_id]), depth + 1)
            r_idx = visit(int(t.children_right[node_id]), depth + 1)
            left_list[my_idx] = l_idx
            right_list[my_idx] = r_idx
            return my_idx

        visit(0, 0)

    return {
        "rf_feat": np.asarray(feat_list, dtype=np.int16),
        "rf_left": np.asarray(left_list, dtype=np.int32),
        "rf_right": np.asarray(right_list, dtype=np.int32),
        "rf_leaf_id": np.asarray(leaf_id_list, dtype=np.int32),
        "rf_roots": np.asarray(roots, dtype=np.int32),
        "rf_leaves": np.vstack(leaf_probs).astype(np.float32),
        "rf_max_depth": np.asarray([max_depth], dtype=np.int32),
    }


def pack_lgbm_booster(gb) -> dict[str, np.ndarray]:
    dump = gb.booster_.dump_model()
    feat_list: list[int] = []
    left_list: list[int] = []
    right_list: list[int] = []
    leaf_val_list: list[float] = []
    roots: list[int] = []
    max_depth = 0

    for tree_info in dump["tree_info"]:
        roots.append(len(feat_list))

        def visit(node: dict, depth: int) -> int:
            nonlocal max_depth
            if depth > max_depth:
                max_depth = depth
            my_idx = len(feat_list)
            feat_list.append(0)
            left_list.append(my_idx)
            right_list.append(my_idx)
            leaf_val_list.append(0.0)

            if "leaf_value" in node:
                leaf_val_list[my_idx] = float(node["leaf_value"])
                return my_idx

            assert node["decision_type"] == "<=" and 0.0 <= node["threshold"] < 1.0
            feat_list[my_idx] = int(node["split_feature"])
            l_idx = visit(node["left_child"], depth + 1)
            r_idx = visit(node["right_child"], depth + 1)
            left_list[my_idx] = l_idx
            right_list[my_idx] = r_idx
            return my_idx

        visit(tree_info["tree_structure"], 0)

    return {
        "gb_feat": np.asarray(feat_list, dtype=np.int16),
        "gb_left": np.asarray(left_list, dtype=np.int32),
        "gb_right": np.asarray(right_list, dtype=np.int32),
        "gb_roots": np.asarray(roots, dtype=np.int32),
        "gb_leaf_val": np.asarray(leaf_val_list, dtype=np.float32),
        "gb_max_depth": np.asarray([max_depth], dtype=np.int32),
    }


def main() -> None:
    src = MODELS_DIR / "disease_model.joblib"
    dest = MODELS_DIR / "disease_model_fast.npz"
    artifact = joblib.load(src)
    ens = artifact["ensemble_model"]
    le = artifact["label_encoder"]
    lr, rf, gb = ens.estimators_

    arrays: dict[str, np.ndarray] = {
        "classes": np.asarray(le.classes_, dtype="U64"),
        "feature_columns": np.asarray(artifact["feature_columns"], dtype="U64"),
        "weights": np.asarray(ens.weights, dtype=np.float32),
        "lr_coef": lr.coef_.astype(np.float32),
        "lr_bias": lr.intercept_.astype(np.float32),
        "symptom_prob_given_disease": artifact["symptom_prob_given_disease"].astype(np.float32),
        "symptom_diagnostic_weight": artifact["symptom_diagnostic_weight"].astype(np.float32),
    }
    arrays.update(pack_rf_forest(rf))
    arrays.update(pack_lgbm_booster(gb))

    np.savez_compressed(dest, **arrays)
    print(f"Saved {dest} ({dest.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
