# -*- coding: utf-8 -*-
"""Train the models and generate answer.csv.

Usage:
    python src/run.py --train data/train.csv --test data/test.csv --out answer.csv
"""
import argparse
import csv
import json
import os
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

import features


# models and thresholds chosen during development
VERTICAL_SETTINGS = {
    "Goods": (["feat4", "old_lgb1", "hgb_new_base"], 325),
    "Realty": (["old_lgb2", "hgb_new_base"], 145),
    "Services": (["pos2", "sv2", "old_lgb1", "hgb_new_base"], 43),
    "Transport": (["old_lgb1", "hgb_new_base"], 661),
}

LGB_PARAMS_1 = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=63,
    n_estimators=800,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    verbose=-1,
    random_state=42,
)

LGB_PARAMS_2 = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=31,
    n_estimators=1000,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    verbose=-1,
    random_state=42,
)


def build_features(csv_path):
    df = pd.read_csv(csv_path, dtype={"chat_id": str})
    print(f"building features: {csv_path} ({len(df)} dialogues)", flush=True)
    return features.build_dataframe(df)


def window_texts(feat):
    return [
        w.replace("<cand>", c)
        for w, c in zip(feat["window_text"].astype(str), feat["cand_text"].astype(str))
    ]


def select_features(feat, feature_sets, name):
    cols = feature_sets[name]
    missing = [c for c in cols if c not in feat.columns]
    if missing:
        raise ValueError(f"missing feature columns for {name}: {missing[:5]}")
    return feat[cols].values.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", default="answer.csv")
    parser.add_argument("--retrain", action="store_true",
                        help="retrain models instead of using the ones in models/")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "feature_sets.json"), encoding="utf-8") as f:
        feature_sets = json.load(f)

    train = build_features(args.train)
    test = build_features(args.test)
    y = train["label"].values

    # text representation used by the final models
    tr_text = window_texts(train)
    te_text = window_texts(test)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=4,
        max_features=120000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    x_text = vectorizer.fit_transform(tr_text)
    t_text = vectorizer.transform(te_text)

    x_dense = select_features(train, feature_sets, "feat2")
    t_dense = select_features(test, feature_sets, "feat2")
    scaler = StandardScaler()
    x_dense = scaler.fit_transform(x_dense)
    t_dense = scaler.transform(t_dense)

    linear = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=30,
        tol=1e-4,
        random_state=42,
        n_jobs=-1,
    )
    x_linear = sp.hstack([x_text, sp.csr_matrix(x_dense)], format="csr")
    t_linear = sp.hstack([t_text, sp.csr_matrix(t_dense)], format="csr")
    linear.fit(x_linear, y)
    tr_linear_score = linear.predict_proba(x_linear)[:, 1].reshape(-1, 1)
    te_linear_score = linear.predict_proba(t_linear)[:, 1].reshape(-1, 1)

    svd = TruncatedSVD(n_components=100, random_state=42)
    z_train = svd.fit_transform(x_text).astype(np.float32)
    z_test = svd.transform(t_text).astype(np.float32)

    x2_train = np.hstack([select_features(train, feature_sets, "feat2"), z_train, tr_linear_score])
    x2_test = np.hstack([select_features(test, feature_sets, "feat2"), z_test, te_linear_score])
    x3_train = np.hstack([select_features(train, feature_sets, "feat3"), z_train, tr_linear_score])
    x3_test = np.hstack([select_features(test, feature_sets, "feat3"), z_test, te_linear_score])
    x4_train = np.hstack([select_features(train, feature_sets, "feat4"), z_train, tr_linear_score])
    x4_test = np.hstack([select_features(test, feature_sets, "feat4"), z_test, te_linear_score])
    x3_base_train = select_features(train, feature_sets, "feat3")
    x3_base_test = select_features(test, feature_sets, "feat3")

    model_files = {
        "old_lgb1": "lgb1.pkl",
        "old_lgb2": "lgb2.pkl",
        "pos2": "lgb_w_pos2.pkl",
        "sv2": "lgb_w_sv2.pkl",
        "hgb_new_base": "hgb_new_base.pkl",
        "feat4": "lgb_feat4.pkl",
    }
    models_dir = os.path.join(os.path.dirname(here), "models")
    use_saved = (not args.retrain) and all(
        os.path.exists(os.path.join(models_dir, name)) for name in model_files.values()
    )
    if use_saved:
        print("loading saved models...", flush=True)
        loaded = {}
        for key, name in model_files.items():
            with open(os.path.join(models_dir, name), "rb") as f:
                loaded[key] = pickle.load(f)
        old_lgb1 = loaded["old_lgb1"]
        old_lgb2 = loaded["old_lgb2"]
        pos2 = loaded["pos2"]
        sv2 = loaded["sv2"]
        hgb_new_base = loaded["hgb_new_base"]
        feat4_model = loaded["feat4"]
    else:
        print("training models...", flush=True)
        old_lgb1 = LGBMClassifier(**LGB_PARAMS_1).fit(x2_train, y)
        old_lgb2 = LGBMClassifier(**LGB_PARAMS_2).fit(x2_train, y)
        pos_weight = np.where(y == 1, 2.0, 1.0)
        pos2 = LGBMClassifier(**LGB_PARAMS_1).fit(x3_train, y, sample_weight=pos_weight)
        services_weight = np.where(train["vertical"].values == "Services", 2.0, 1.0)
        sv2 = LGBMClassifier(**LGB_PARAMS_1).fit(x3_train, y, sample_weight=services_weight)
        hgb_new_base = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            min_samples_leaf=30,
            random_state=42,
        ).fit(x3_base_train, y)
        feat4_model = LGBMClassifier(**LGB_PARAMS_1).fit(x4_train, y)

    scores = {
        "old_lgb1": old_lgb1.predict_proba(x2_test)[:, 1],
        "old_lgb2": old_lgb2.predict_proba(x2_test)[:, 1],
        "pos2": pos2.predict_proba(x3_test)[:, 1],
        "sv2": sv2.predict_proba(x3_test)[:, 1],
        "hgb_new_base": hgb_new_base.predict_proba(x3_base_test)[:, 1],
        "feat4": feat4_model.predict_proba(x4_test)[:, 1],
    }

    pred = {}
    for vertical, (model_names, count) in VERTICAL_SETTINGS.items():
        mask = (test["vertical"].values == vertical)
        part = test.loc[mask, ["chat_id", "cand_text"]].copy()
        part["chat_id"] = part["chat_id"].astype(str)
        part["score"] = np.mean([scores[name][mask] for name in model_names], axis=0)
        best = (
            part.sort_values(["chat_id", "score"], ascending=[True, False])
            .drop_duplicates("chat_id")
            .sort_values("score", ascending=False)
        )
        chosen = best.head(count)
        print(f"{vertical}: selected {len(chosen)} dialogues", flush=True)
        for chat_id, cand_text in zip(chosen["chat_id"], chosen["cand_text"]):
            pred[chat_id] = cand_text

    test_ids = pd.read_csv(args.test, dtype={"chat_id": str})["chat_id"].astype(str)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for chat_id in test_ids:
            writer.writerow([chat_id, pred.get(chat_id, "NONE")])
    print(f"wrote {args.out}: {len(test_ids)} rows", flush=True)


if __name__ == "__main__":
    main()
