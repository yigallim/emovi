import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils.constant import IDX_TO_EMOTION

def summarize_datasets(dataset_splits, split_names=("Train", "Valid", "Test"), include_combined=False):
    """
    Summarize datasets:
      - summary_df: one row per dataset (optionally add FULL (Combined))
      - class_distributions: always includes each dataset, and FULL (Combined)
    """
    summary_data = []
    class_distributions = {}

    full_train_list, full_valid_list, full_test_list = [], [], []

    for name, (train_set, valid_set, test_set) in dataset_splits.items():
        train_labels = [label for _, label in train_set.samples]
        valid_labels = [label for _, label in valid_set.samples]
        test_labels  = [label for _, label in test_set.samples]

        full_train_list.extend(train_labels)
        full_valid_list.extend(valid_labels)
        full_test_list.extend(test_labels)

        df = pd.DataFrame({
            "Class Index": range(len(IDX_TO_EMOTION)),
            "Emotion": [IDX_TO_EMOTION[idx] for idx in range(len(IDX_TO_EMOTION))],
            "Train": pd.Series(train_labels).value_counts().sort_index().reindex(range(len(IDX_TO_EMOTION)), fill_value=0).values,
            "Valid": pd.Series(valid_labels).value_counts().sort_index().reindex(range(len(IDX_TO_EMOTION)), fill_value=0).values,
            "Test":  pd.Series(test_labels).value_counts().sort_index().reindex(range(len(IDX_TO_EMOTION)), fill_value=0).values
        })
        df["Total"] = df[["Train", "Valid", "Test"]].sum(axis=1)
        class_distributions[name] = df

        summary_data.append([
            name,
            len(train_set),
            len(valid_set),
            len(test_set),
            len(train_set) + len(valid_set) + len(test_set)
        ])

    full_df = pd.DataFrame({
        "Class Index": range(len(IDX_TO_EMOTION)),
        "Emotion": [IDX_TO_EMOTION[idx] for idx in range(len(IDX_TO_EMOTION))],
        "Train": pd.Series(full_train_list).value_counts().sort_index().reindex(range(len(IDX_TO_EMOTION)), fill_value=0).values,
        "Valid": pd.Series(full_valid_list).value_counts().sort_index().reindex(range(len(IDX_TO_EMOTION)), fill_value=0).values,
        "Test":  pd.Series(full_test_list).value_counts().sort_index().reindex(range(len(IDX_TO_EMOTION)), fill_value=0).values
    })
    full_df["Total"] = full_df[["Train", "Valid", "Test"]].sum(axis=1)
    class_distributions["FULL (Combined)"] = full_df

    if include_combined:
        summary_data.append([
            "FULL (Combined)",
            len(full_train_list),
            len(full_valid_list),
            len(full_test_list),
            len(full_train_list) + len(full_valid_list) + len(full_test_list)
        ])

    summary_df = pd.DataFrame(summary_data, columns=["Dataset", *split_names, "Total"])

    return summary_df, class_distributions

def build_breakdowns_table(dataset_splits, include_combined=True):
    """
    Build a breakdown table:
      - For each individual dataset: columns = Train, Valid, Test
      - For FULL (Combined): a single 'Total' column only (no Train/Valid/Test)
      - Bottom 'Total' row sums across classes for each column
    """
    class_indices = list(range(len(IDX_TO_EMOTION)))
    row_labels = [IDX_TO_EMOTION[i] for i in class_indices]

    def count_labels(labels):
        s = pd.Series(labels).value_counts().sort_index()
        return s.reindex(class_indices, fill_value=0).astype(int).values

    blocks = []

    for name, (train_set, valid_set, test_set) in dataset_splits.items():
        train = count_labels([y for _, y in train_set.samples])
        valid = count_labels([y for _, y in valid_set.samples])
        test  = count_labels([y for _, y in test_set.samples])

        blocks.append(pd.DataFrame({
            (name, "Train"): train,
            (name, "Valid"): valid,
            (name, "Test"):  test,
        }, index=row_labels))

    if include_combined:
        full_labels = []
        for _, (tr, va, te) in dataset_splits.items():
            full_labels.extend([y for _, y in tr.samples])
            full_labels.extend([y for _, y in va.samples])
            full_labels.extend([y for _, y in te.samples])

        total = count_labels(full_labels)

        blocks.append(pd.DataFrame({
            ("Total", ""): total
        }, index=row_labels))

    breakdown_table = pd.concat(blocks, axis=1)
    breakdown_table.columns = pd.MultiIndex.from_tuples(
        breakdown_table.columns, names=["Dataset", "Split"]
    )

    total_row = breakdown_table.sum(axis=0).to_frame().T
    total_row.index = ["Total"]

    breakdown_table = pd.concat([breakdown_table, total_row], axis=0)

    return breakdown_table.fillna(0).astype(int)

def plot_capped_distribution(full_df, title="Combined Distribution (After Capping)"):
    order = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    full_df = full_df.set_index("Emotion").loc[order].reset_index()
    emotions = full_df["Emotion"].tolist()
    train = full_df["Train"].to_numpy()
    valid = full_df["Valid"].to_numpy()
    test  = full_df["Test"].to_numpy()

    x = np.arange(len(emotions))
    width = 0.28

    fig, ax = plt.subplots(figsize=(10, 5))
    r1 = ax.bar(x - width, train, width, label="Train")
    r2 = ax.bar(x,         valid, width, label="Valid")
    r3 = ax.bar(x + width, test,  width, label="Test")

    ax.set_title(title)
    ax.set_ylabel("Image count")
    ax.set_xticks(x, emotions, rotation=0)

    # Place legend outside the plot
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)

    # Add value labels
    for bars in (r1, r2, r3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.annotate(f"{int(h)}",
                            xy=(b.get_x() + b.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    plt.show()

