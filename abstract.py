# -*- coding: utf-8 -*-
"""
Improved English News Summarization with Traditional Machine Learning

Improvements:
1. Read train/test data (tab-separated, no header)
2. Split article into sentences
3. Build oracle pseudo labels using greedy ROUGE-L gain
4. Train traditional ML models to score sentence importance
5. Use word-budget + MMR to select sentences
6. Save strict submission file
"""

import re
import csv
import numpy as np
import pandas as pd

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor


# =========================================================
# 1. Path & Config
# =========================================================
TRAIN_PATH = r"D:/python3.13.7/my code/机器学习/train_dataset.csv"
TEST_PATH = r"D:/python3.13.7/my code/机器学习/test_dataset.csv"
SUBMIT_PATH = r"D:/python3.13.7/my code/机器学习/submission.csv"

INDEX_COL = "Index"
TEXT_COL = "Content"
TARGET_COL = "Target"
TITLE_COL = None

# Better defaults
MAX_CAND_SENT = 18
MAX_SUMMARY_SENT = 3
MMR_LAMBDA = 0.75
RANDOM_STATE = 42


# =========================================================
# 2. Data Loading
# =========================================================
def load_train_data(path):
    df = pd.read_csv(
        path,
        sep="\t",
        encoding="utf-8-sig",
        header=None,
        names=[INDEX_COL, TEXT_COL, TARGET_COL],
        dtype=str,
        engine="python",
        quoting=csv.QUOTE_MINIMAL
    )
    return df


def load_test_data(path):
    df = pd.read_csv(
        path,
        sep="\t",
        encoding="utf-8-sig",
        header=None,
        names=[INDEX_COL, TEXT_COL],
        dtype=str,
        engine="python",
        quoting=csv.QUOTE_MINIMAL
    )
    return df


# =========================================================
# 3. Basic Text Processing
# =========================================================
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = text.replace("\t", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text):
    """
    English sentence splitting with simple abbreviation protection.
    """
    text = clean_text(text)
    if not text:
        return []

    text = re.sub(r'\b(Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc)\.', r'\1<prd>', text, flags=re.IGNORECASE)
    text = text.replace("U.S.", "US<prd>")
    text = text.replace("U.K.", "UK<prd>")
    text = text.replace("e.g.", "eg<prd>")
    text = text.replace("i.e.", "ie<prd>")

    parts = re.split(r'([.!?])', text)
    sents = []

    for i in range(0, len(parts) - 1, 2):
        sent = (parts[i] + parts[i + 1]).strip()
        sent = sent.replace("<prd>", ".")
        if sent:
            sents.append(sent)

    if len(parts) % 2 == 1:
        tail = parts[-1].strip().replace("<prd>", ".")
        if tail:
            sents.append(tail)

    sents = [s.strip() for s in sents if len(s.strip()) >= 3]
    return sents


def tokenize_words(text):
    text = clean_text(text).lower()
    return re.findall(r"[a-z0-9]+", text)


def word_set(text):
    return set(tokenize_words(text))


def count_words(text):
    return len(tokenize_words(text))


# =========================================================
# 4. ROUGE-L and Label Helpers
# =========================================================
def lcs_length_words(a_words, b_words):
    if len(a_words) < len(b_words):
        short_, long_ = a_words, b_words
    else:
        short_, long_ = b_words, a_words

    prev = [0] * (len(short_) + 1)
    for x in long_:
        curr = [0]
        for j, y in enumerate(short_, start=1):
            if x == y:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l_f1_word(pred, ref):
    pred_words = tokenize_words(pred)
    ref_words = tokenize_words(ref)

    if not pred_words or not ref_words:
        return 0.0

    lcs = lcs_length_words(pred_words, ref_words)
    p = lcs / len(pred_words)
    r = lcs / len(ref_words)

    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def overlap_f1_words(sent, summary):
    sent_words = tokenize_words(sent)
    summ_words = tokenize_words(summary)

    if not sent_words or not summ_words:
        return 0.0

    c1 = Counter(sent_words)
    c2 = Counter(summ_words)
    overlap = sum((c1 & c2).values())

    p = overlap / len(sent_words)
    r = overlap / len(summ_words)

    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def rouge_l_gain(candidate_summary, gold_summary):
    return rouge_l_f1_word(candidate_summary, gold_summary)


def greedy_oracle_labels(sentences, gold_summary, max_select=3):
    """
    Greedy oracle labels using ROUGE-L gain.
    Returns per-sentence gain scores.
    """
    n = len(sentences)
    labels = [0.0] * n

    if n == 0 or not clean_text(gold_summary):
        return labels

    selected = []
    current_score = 0.0

    for _ in range(min(max_select, n)):
        best_i = None
        best_gain = 0.0
        best_score = current_score

        for i in range(n):
            if i in selected:
                continue

            trial_ids = sorted(selected + [i])
            trial_summary = " ".join(sentences[j] for j in trial_ids)
            score = rouge_l_gain(trial_summary, gold_summary)
            gain = score - current_score

            if gain > best_gain:
                best_gain = gain
                best_i = i
                best_score = score

        if best_i is None or best_gain <= 0:
            break

        selected.append(best_i)
        labels[best_i] = best_gain
        current_score = best_score

    return labels


def jaccard_sim(a, b):
    sa = word_set(a)
    sb = word_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# =========================================================
# 5. Build Sentence-Level Dataset
# =========================================================
def build_sentence_dataset(df, text_col, target_col=None, title_col=None, max_cand_sent=18):
    rows = []

    for _, row in df.iterrows():
        article = clean_text(row[text_col])
        summary = clean_text(row[target_col]) if target_col else ""
        title = clean_text(row[title_col]) if title_col else ""

        sents = split_sentences(article)
        if not sents and article:
            sents = [article]

        sents = sents[:max_cand_sent]
        num_sents = len(sents)
        doc_len = max(len(article), 1)
        lead_text = " ".join(sents[:2]) if sents else ""

        if target_col:
            oracle_labels = greedy_oracle_labels(
                sents,
                summary,
                max_select=max(2, MAX_SUMMARY_SENT)
            )
        else:
            oracle_labels = [np.nan] * len(sents)

        for i, sent in enumerate(sents):
            label = oracle_labels[i]

            rows.append({
                "article": article,
                "title": title,
                "summary": summary,
                "sent": sent,
                "sent_id": i,
                "num_sents": num_sents,
                "doc_len": doc_len,
                "sent_len": len(sent),
                "word_cnt": count_words(sent),
                "pos_norm": i / max(num_sents - 1, 1),
                "rev_pos_norm": (num_sents - 1 - i) / max(num_sents - 1, 1),
                "is_first": 1 if i == 0 else 0,
                "is_second": 1 if i == 1 else 0,
                "is_last": 1 if i == num_sents - 1 else 0,
                "len_ratio": len(sent) / doc_len,
                "digit_cnt": sum(ch.isdigit() for ch in sent),
                "comma_cnt": sent.count(","),
                "colon_cnt": sent.count(":"),
                "quote_cnt": sent.count('"') + sent.count("'"),
                "title_exist": 1 if title else 0,
                "lead_text": lead_text,
                "label": label
            })

    return pd.DataFrame(rows)


# =========================================================
# 6. Feature Engineering
# =========================================================
def fit_vectorizers(train_sent_df):
    sent_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        stop_words="english",
        lowercase=True,
        sublinear_tf=True
    )

    X_sent = sent_vectorizer.fit_transform(train_sent_df["sent"].fillna(""))

    doc_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        stop_words="english",
        lowercase=True,
        sublinear_tf=True
    )

    corpus = pd.concat([
        train_sent_df["article"].fillna(""),
        train_sent_df["lead_text"].fillna(""),
        train_sent_df["title"].fillna("")
    ], axis=0).tolist()

    doc_vectorizer.fit(corpus)

    return sent_vectorizer, doc_vectorizer, X_sent


def make_dense_features(df, doc_vectorizer):
    sent_vec = doc_vectorizer.transform(df["sent"].fillna(""))
    art_vec = doc_vectorizer.transform(df["article"].fillna(""))
    lead_vec = doc_vectorizer.transform(df["lead_text"].fillna(""))
    title_vec = doc_vectorizer.transform(df["title"].fillna(""))

    sim_doc = np.asarray(sent_vec.multiply(art_vec).sum(axis=1)).ravel()
    sim_lead = np.asarray(sent_vec.multiply(lead_vec).sum(axis=1)).ravel()
    sim_title = np.asarray(sent_vec.multiply(title_vec).sum(axis=1)).ravel()

    X_dense = np.column_stack([
        df["sent_id"].values,
        df["num_sents"].values,
        df["doc_len"].values,
        df["sent_len"].values,
        df["word_cnt"].values,
        df["pos_norm"].values,
        df["rev_pos_norm"].values,
        df["is_first"].values,
        df["is_second"].values,
        df["is_last"].values,
        df["len_ratio"].values,
        df["digit_cnt"].values,
        df["comma_cnt"].values,
        df["colon_cnt"].values,
        df["quote_cnt"].values,
        df["title_exist"].values,
        sim_doc,
        sim_lead,
        sim_title
    ]).astype(np.float32)

    return X_dense


def transform_features(df, sent_vectorizer, doc_vectorizer):
    X_sent = sent_vectorizer.transform(df["sent"].fillna(""))
    X_dense = make_dense_features(df, doc_vectorizer)
    return X_sent, X_dense


# =========================================================
# 7. Train Models
# =========================================================
def train_models(train_sent_df):
    if len(train_sent_df) == 0:
        raise ValueError("Sentence-level training data is empty.")

    y = train_sent_df["label"].values.astype(np.float32)

    sent_vectorizer, doc_vectorizer, X_train_sent = fit_vectorizers(train_sent_df)
    X_train_dense = make_dense_features(train_sent_df, doc_vectorizer)

    model_ridge = Ridge(alpha=1.5, random_state=RANDOM_STATE)
    model_ridge.fit(X_train_sent, y)

    model_gbdt = HistGradientBoostingRegressor(
        max_depth=6,
        learning_rate=0.06,
        max_iter=250,
        min_samples_leaf=20,
        random_state=RANDOM_STATE
    )
    model_gbdt.fit(X_train_dense, y)

    return {
        "sent_vectorizer": sent_vectorizer,
        "doc_vectorizer": doc_vectorizer,
        "ridge": model_ridge,
        "gbdt": model_gbdt
    }


def predict_sentence_scores(sent_df, model_pack):
    if len(sent_df) == 0:
        return np.array([])

    X_sent, X_dense = transform_features(
        sent_df,
        model_pack["sent_vectorizer"],
        model_pack["doc_vectorizer"]
    )

    p1 = model_pack["ridge"].predict(X_sent)
    p2 = model_pack["gbdt"].predict(X_dense)

    pred = 0.55 * p1 + 0.45 * p2
    return pred


# =========================================================
# 8. Summary Generation
# =========================================================
def estimate_budget_ratio(train_df, text_col, target_col):
    text_len = train_df[text_col].fillna("").astype(str).apply(count_words).clip(lower=1)
    summ_len = train_df[target_col].fillna("").astype(str).apply(count_words)

    ratio = (summ_len / text_len).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ratio) == 0:
        return 0.18

    ratio = ratio.clip(0.03, 0.40)
    return float(ratio.mean())


def select_summary_sentences(candidates, scores, budget, max_summary_sent=3, mmr_lambda=0.75):
    """
    candidates: [(sent_id, sent_text), ...]
    budget: word budget
    """
    if not candidates:
        return ""

    selected = []
    remain = list(range(len(candidates)))
    used_len = 0

    while remain and len(selected) < max_summary_sent:
        best_i = None
        best_value = -1e18

        for i in remain:
            sent = candidates[i][1]
            sent_len = count_words(sent)

            if selected and used_len + sent_len > budget:
                continue

            redundancy = 0.0
            if selected:
                redundancy = max(jaccard_sim(sent, candidates[j][1]) for j in selected)

            value = mmr_lambda * scores[i] - (1 - mmr_lambda) * redundancy

            # stronger lead bias for news
            if candidates[i][0] == 0:
                value += 0.05
            elif candidates[i][0] == 1:
                value += 0.03
            elif candidates[i][0] == 2:
                value += 0.01

            if value > best_value:
                best_value = value
                best_i = i

        if best_i is None:
            break

        selected.append(best_i)
        used_len += count_words(candidates[best_i][1])
        remain.remove(best_i)

        if used_len >= budget:
            break

    if not selected:
        selected = [int(np.argmax(scores))]

    selected = sorted(selected, key=lambda x: candidates[x][0])
    summary = " ".join(candidates[i][1] for i in selected).strip()

    # hard trim by word budget
    words = tokenize_words(summary)
    if len(words) > budget:
        words = words[:budget]
        summary = " ".join(words)

    return summary


def generate_summaries(article_df, sent_df, sent_scores, index_col, text_col, budget_ratio):
    sent_df = sent_df.copy()
    sent_df["pred"] = sent_scores

    results = []
    ptr = 0

    for _, row in article_df.iterrows():
        article = clean_text(row[text_col])
        idx_val = row[index_col]

        sents = split_sentences(article)
        if not sents and article:
            sents = [article]
        sents = sents[:MAX_CAND_SENT]

        n = len(sents)
        curr = sent_df.iloc[ptr:ptr + n]
        ptr += n

        candidates = list(zip(curr["sent_id"].tolist(), curr["sent"].tolist()))
        scores = curr["pred"].values if len(curr) > 0 else np.array([])

        article_word_count = max(1, count_words(article))
        budget = int(max(8, min(60, article_word_count * budget_ratio)))

        if len(candidates) > 0:
            summary = select_summary_sentences(
                candidates=candidates,
                scores=scores,
                budget=budget,
                max_summary_sent=MAX_SUMMARY_SENT,
                mmr_lambda=MMR_LAMBDA
            )
        else:
            summary = ""

        if not summary:
            summary = sents[0] if sents else ""

        results.append({
            "Index": idx_val,
            "Target": summary
        })

    return pd.DataFrame(results)


# =========================================================
# 9. Local Validation
# =========================================================
def evaluate_local(valid_df, pred_df, index_col, target_col):
    pred_df_eval = pred_df.rename(columns={"Target": "PredictedSummary"})

    merged = valid_df[[index_col, target_col]].merge(
        pred_df_eval,
        left_on=index_col,
        right_on="Index",
        how="left"
    )

    scores = []
    for _, row in merged.iterrows():
        pred = clean_text(row["PredictedSummary"])
        ref = clean_text(row[target_col])
        scores.append(rouge_l_f1_word(pred, ref))

    return float(np.mean(scores))


# =========================================================
# 10. Submission Save & Validate
# =========================================================
def sanitize_submission_text(text):
    text = "" if pd.isna(text) else str(text)
    text = text.replace("\t", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def save_submission_strict(submit_df, path):
    submit_df = submit_df[["Index", "Target"]].copy()
    submit_df["Index"] = submit_df["Index"].astype(str).str.strip()
    submit_df["Target"] = submit_df["Target"].apply(sanitize_submission_text)

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for _, row in submit_df.iterrows():
            f.write(f"{row['Index']}\t{row['Target']}\n")


def validate_submission_file(path, expected_rows=None):
    print("\n===== Validate Submission File =====")
    with open(path, "rb") as f:
        raw = f.read()

    if raw.startswith(b"\xef\xbb\xbf"):
        print("Error: file has UTF-8 BOM")
    else:
        print("Encoding check: UTF-8 without BOM (pass)")

    try:
        text = raw.decode("utf-8")
        print("UTF-8 decode: pass")
    except UnicodeDecodeError:
        print("Error: invalid UTF-8 encoding")
        return

    lines = text.splitlines()
    print("Total lines:", len(lines))

    if expected_rows is not None and len(lines) != expected_rows:
        print(f"Warning: expected {expected_rows} lines, got {len(lines)}")

    bad_lines = []
    for i, line in enumerate(lines, start=1):
        parts = line.split("\t")
        if len(parts) != 2:
            bad_lines.append((i, len(parts), line[:120]))

    if bad_lines:
        print("Error: some lines do not have exactly 2 tab-separated fields.")
        for item in bad_lines[:10]:
            print(item)
    else:
        print("Column count check: pass")

    indices = []
    empty_targets = []

    for i, line in enumerate(lines, start=1):
        parts = line.split("\t")
        if len(parts) == 2:
            idx, target = parts
            indices.append(idx)
            if target.strip() == "":
                empty_targets.append(i)

    if len(indices) != len(set(indices)):
        print("Warning: duplicate Index values found")
    else:
        print("Index uniqueness check: pass")

    if empty_targets:
        print("Warning: empty Target lines found, first 10:", empty_targets[:10])
    else:
        print("Empty Target check: pass")

    print("Preview first 5 lines:")
    for line in lines[:5]:
        print(repr(line))
    print("===== Validation End =====\n")


# =========================================================
# 11. Main
# =========================================================
def main():
    print("Reading data...")
    train_df = load_train_data(TRAIN_PATH)
    test_df = load_test_data(TEST_PATH)

    print("train_df shape:", train_df.shape)
    print("test_df shape :", test_df.shape)
    print(train_df.head(2))
    print(test_df.head(2))

    for col in [TEXT_COL, TARGET_COL]:
        if col in train_df.columns:
            train_df[col] = train_df[col].fillna("").astype(str)

    if TEXT_COL in test_df.columns:
        test_df[TEXT_COL] = test_df[TEXT_COL].fillna("").astype(str)

    if TITLE_COL is not None:
        train_df[TITLE_COL] = train_df[TITLE_COL].fillna("").astype(str)
        test_df[TITLE_COL] = test_df[TITLE_COL].fillna("").astype(str)

    print("Split train/valid...")
    tr_df, va_df = train_test_split(
        train_df,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

    print("Build sentence-level training data...")
    tr_sent_df = build_sentence_dataset(
        tr_df,
        text_col=TEXT_COL,
        target_col=TARGET_COL,
        title_col=TITLE_COL,
        max_cand_sent=MAX_CAND_SENT
    )

    va_sent_df = build_sentence_dataset(
        va_df,
        text_col=TEXT_COL,
        target_col=TARGET_COL,
        title_col=TITLE_COL,
        max_cand_sent=MAX_CAND_SENT
    )

    print("tr_sent_df shape:", tr_sent_df.shape)
    print("va_sent_df shape:", va_sent_df.shape)

    print("Training models...")
    model_pack = train_models(tr_sent_df)

    print("Predicting validation sentence scores...")
    va_scores = predict_sentence_scores(va_sent_df, model_pack)

    budget_ratio = estimate_budget_ratio(tr_df, TEXT_COL, TARGET_COL)
    print(f"Estimated summary word ratio: {budget_ratio:.4f}")

    print("Generating validation summaries...")
    va_pred_df = generate_summaries(
        article_df=va_df,
        sent_df=va_sent_df,
        sent_scores=va_scores,
        index_col=INDEX_COL,
        text_col=TEXT_COL,
        budget_ratio=budget_ratio
    )

    local_score = evaluate_local(va_df, va_pred_df, INDEX_COL, TARGET_COL)
    print(f"Local validation ROUGE-L(F1, word-level): {local_score:.6f}")

    print("Retraining on full training set...")
    full_sent_df = build_sentence_dataset(
        train_df,
        text_col=TEXT_COL,
        target_col=TARGET_COL,
        title_col=TITLE_COL,
        max_cand_sent=MAX_CAND_SENT
    )
    full_model = train_models(full_sent_df)

    print("Building sentence-level test data...")
    test_sent_df = build_sentence_dataset(
        test_df,
        text_col=TEXT_COL,
        target_col=None,
        title_col=TITLE_COL,
        max_cand_sent=MAX_CAND_SENT
    )

    print("Predicting test sentence scores...")
    test_scores = predict_sentence_scores(test_sent_df, full_model)

    print("Generating test summaries...")
    submit_df = generate_summaries(
        article_df=test_df,
        sent_df=test_sent_df,
        sent_scores=test_scores,
        index_col=INDEX_COL,
        text_col=TEXT_COL,
        budget_ratio=budget_ratio
    )

    print("Saving submission...")
    save_submission_strict(submit_df, SUBMIT_PATH)

    print(f"Submission file saved to: {SUBMIT_PATH}")
    print(submit_df.head())

    validate_submission_file(SUBMIT_PATH, expected_rows=len(test_df))


if __name__ == "__main__":
    main()
