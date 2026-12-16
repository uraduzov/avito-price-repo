# -*- coding: utf-8 -*-
"""Small checks before sending the file to Stepik.

Usage:
    python src/validate.py --test data/test.csv --answer answer.csv
    python src/validate.py --val data/val.csv
"""
import argparse
import json

import pandas as pd

import prices


def check_answer(test_path, answer_path):
    test = pd.read_csv(test_path, dtype={"chat_id": str})
    answer = pd.read_csv(answer_path, dtype={"chat_id": str}, keep_default_na=False)
    assert list(answer.columns) == ["chat_id", "target_price"], answer.columns
    assert len(answer) == len(test), (len(answer), len(test))
    assert set(answer["chat_id"]) == set(test["chat_id"]), "chat_id mismatch"
    assert (answer["target_price"].astype(str).str.len() > 0).all(), "empty target_price"
    print("answer.csv looks ok")
    print(answer["target_price"].eq("NONE").value_counts().to_dict())


def check_coverage(val_path):
    df = pd.read_csv(val_path, dtype={"chat_id": str})
    total = {v: 0 for v in ["Goods", "Realty", "Services", "Transport"]}
    covered = dict(total)
    for _, row in df.iterrows():
        if row["target"] == "NONE":
            continue
        v = row["vertical"]
        total[v] += 1
        texts = []
        for msg in json.loads(row["payload"]):
            for cand, _, _ in prices.generate_candidates(msg.get("text", "") or ""):
                texts.append(cand)
        if row["target"] in texts:
            covered[v] += 1
    for v in total:
        rate = covered[v] / total[v] if total[v] else 0
        print(f"{v}: target found in candidates {covered[v]}/{total[v]} = {rate:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test")
    parser.add_argument("--answer")
    parser.add_argument("--val")
    args = parser.parse_args()
    if args.test and args.answer:
        check_answer(args.test, args.answer)
    if args.val:
        check_coverage(args.val)


if __name__ == "__main__":
    main()
