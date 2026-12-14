import numpy as np
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt

from datasets import load_dataset

DATASET_ID = "dair-ai/emotion"

emotion_dataset = load_dataset(DATASET_ID)

train = emotion_dataset["train"]
validation = emotion_dataset["validation"]
test = emotion_dataset["test"]

label_feature = emotion_dataset["train"].features["label"]

# Conversion du Training Set
df_train = train.to_pandas()

# Conversion du Validation Set
df_validation = validation.to_pandas()

# Conversion du Test Set
df_test = test.to_pandas()

# Conserver les colonnes utiles
df_train = df_train[["text", "label"]].copy()
df_validation = df_validation[["text", "label"]].copy()
df_test = df_test[["text", "label"]].copy()

label_names = train.features["label"].names

id2label = {
    index: name
    for index, name in enumerate(label_names)
}

print(id2label)

df_train_eda = df_train.copy()

df_train_eda["emotion"] = (
    df_train_eda["label"].map(id2label)
)

print(df_train_eda.head())

class_percentages = (
    df_train_eda["emotion"]
    .value_counts(normalize=True) * 100
)

print(class_percentages)

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df_train_eda,
    x="emotion",
    order=label_names
)

plt.title("Distribution of Emotions in Training Set")
plt.xlabel("Emotion")
plt.ylabel("Number of Samples")

plt.xticks(rotation=30)

plt.tight_layout()
plt.show()


class_counts = (
    df_train_eda["emotion"]
    .value_counts()
    .reindex(label_names, fill_value=0)
)

class_percentages = (
    class_counts / class_counts.sum() * 100
)

distribution_df = pd.DataFrame({
    "count": class_counts,
    "percentage": class_percentages.round(2)
})

print(distribution_df)


majority_class = class_counts.idxmax()

observed_counts = class_counts[class_counts > 0]

minority_class = observed_counts.idxmin()

imbalance_ratio = (
    observed_counts.max() / observed_counts.min()
)

print("Majority class:", majority_class)
print("Minority class:", minority_class)
print("Imbalance ratio:", round(imbalance_ratio, 2))


