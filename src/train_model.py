import math
import os
import pickle
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np
import tensorflow as tf
from keras import backend as K
from keras import layers
from keras.callbacks import CSVLogger, LearningRateScheduler
from keras.utils import to_categorical
from numpy import linalg as LA
from sklearn.metrics import classification_report

import common_folders
from ligand_specification import LIGAND_TYPES_WNIL

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# Create a ConfigProto that allows GPU memory to grow as needed.
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

totalnumbertypes = len(LIGAND_TYPES_WNIL)
posnil_atmtype = totalnumbertypes - 1


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.2):
        super().__init__()
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim,
            kernel_regularizer=keras.regularizers.L2(5e-4),
        )
        self.ffn = keras.Sequential(
            [
                layers.Dense(
                    ff_dim,
                    activation="relu",
                    kernel_regularizer=keras.regularizers.L2(5e-4),
                ),
                layers.Dense(embed_dim, kernel_regularizer=keras.regularizers.L2(5e-4)),
            ]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-5)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-5)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=None):
        x_normed = self.layernorm1(inputs)
        attn_output = self.att(x_normed, x_normed)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = inputs + attn_output
        out1_normed = self.layernorm2(out1)
        ffn_output = self.ffn(out1_normed)
        ffn_output = self.dropout2(ffn_output, training=training)
        return out1 + ffn_output


class AtomEmbedding(layers.Layer):
    def __init__(self, num_atom_types, embed_dim):
        super().__init__()
        self.token_emb = layers.Embedding(
            input_dim=num_atom_types, output_dim=embed_dim
        )

    def call(self, inputs):
        return self.token_emb(inputs)


def pad_distances(seq, length=common_folders.MAXLEN, min_dist=False, from_array=False):
    new_seq = []
    for i in range(len(seq)):
        if len(seq[i]) >= length:
            new_seq.append(seq[i][:length])  # in this case add the limit of vectors
        elif from_array:
            pad = np.zeros((length - len(seq[i]), 3), dtype=seq[i].dtype)
            new_seq.append(np.concatenate([seq[i], pad], axis=0))
        else:
            new_seq.append(
                seq[i] + [[0, 0, 0]] * (length - len(seq[i]))
            )  # in this situation complete the missing data with zeros
    if min_dist:
        new_seq = np.array(new_seq)
        assert new_seq.shape == (len(seq), length, 3)
        return new_seq, LA.norm(new_seq[:, 0, :], axis=1)
    else:
        return np.array(new_seq)


def remove_imbalance(x1, x2, y, min_count=None, one_vs_all=None):
    """
    Generates new, balanced datasets (x1_new, x2_new, y_new) containing exactly `min_count`
    samples of the “target” class (y == one_vs_all) and `min_count` samples of the “non-target” class.
    If min_count is None, it defaults to the smaller of (number of positives, number of negatives).
    Returns three lists: x1_new, x2_new, and y_new (with binary labels: 0 = target, 1 = non-target).
    """
    y = np.array(y)
    # Indices of positive (target) and negative (others)
    pos_idx = np.where(y == one_vs_all)[0]
    neg_idx = np.where(y != one_vs_all)[0]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return [], [], []

    if min_count is None:
        min_count = min(len(pos_idx), len(neg_idx))

    # Sample without replacement
    pos_sel = np.random.choice(pos_idx, size=min_count, replace=False)
    neg_sel = np.random.choice(neg_idx, size=min_count, replace=False)

    # Combine and shuffle
    combined = np.concatenate([pos_sel, neg_sel])
    np.random.shuffle(combined)

    x1_new = [x1[i] for i in combined]
    x2_new = [x2[i] for i in combined]
    y_new = [0 if y[i] == one_vs_all else 1 for i in combined]

    return x1_new, x2_new, y_new


def load_atomtype_data(
    train,
    test,
    cache: Path,
    maxlen=common_folders.MAXLEN,
    min_count=None,
    num_sets=1,
    one_vs_all=None,
):
    x1_train_ = train["distances"]
    x2_train_ = train["protein_types"]
    y_train_ = np.array(train["targets"])
    x1_test = test["distances"]
    x2_test = test["protein_types"]
    y_test = np.array(test["targets"])
    print("Number of total train samples:", len(x1_train_), flush=True)
    print("Number of total test samples:", len(x1_test), flush=True)
    # y_test contains all non-hydrogen atoms in the testset times 2 (one nil per atom)
    out_dim = 2
    # evens the data for testing
    x1_test, x2_test, y_test = remove_imbalance(
        x1_test, x2_test, y_test, min_count=None, one_vs_all=one_vs_all
    )  # creates random subset of pos and negative samples with same size
    if not len(y_test):
        return False, False, False, False
    y_test = to_categorical(np.array(y_test))
    x1_test = pad_distances(x1_test, length=maxlen, from_array=True)
    x2_test = keras.preprocessing.sequence.pad_sequences(
        np.array(x2_test, dtype=object),
        maxlen=maxlen,
        padding="post",
        truncating="post",
    )
    for i in range(num_sets):
        # evens the data for training
        print("      train set", i, "/", num_sets)
        x1_train, x2_train, y_train = remove_imbalance(
            x1_train_, x2_train_, y_train_, min_count=min_count, one_vs_all=one_vs_all
        )
        if not len(y_train):
            return False, False, False, False
        y_train = to_categorical(np.array(y_train))
        x1_train = pad_distances(x1_train, length=maxlen, from_array=True)
        x2_train = keras.preprocessing.sequence.pad_sequences(
            np.array(x2_train, dtype=object),
            maxlen=maxlen,
            padding="post",
            truncating="post",
        )
        np.save(cache / f"y_{i}.npy", y_train)
        np.save(cache / f"x1_{i}.npy", x1_train)
        np.save(cache / f"x2_{i}.npy", x2_train)

    return x1_test, x2_test, y_test, out_dim


def cosine_lr_schedule(current_epoch, total_epochs, base_lr, final_lr=1e-5):
    t = current_epoch / (total_epochs - 1 + 1e-3)
    return final_lr + 0.5 * (base_lr - final_lr) * (1 + math.cos(math.pi * t))


def create_model(
    maxlen=common_folders.MAXLEN,
    num_atom_types=21,
    num_heads=4,
    ff_dim=64,
    dropout_rate=0.2,
    start_lr=8e-4,
):
    """
    creates the TPM model
    """
    input0 = keras.layers.Input(shape=(maxlen, 3), name="distance_vectors")
    input1 = keras.layers.Input(shape=(maxlen,), name="protein_atom_types")
    # embed
    embed_dim = ff_dim // 2
    x = layers.Dense(embed_dim, name="emb_pos")(input0)
    embedding_layer = AtomEmbedding(num_atom_types, embed_dim)
    at = embedding_layer(input1)
    merge = keras.layers.concatenate([x, at], name="merge")
    # process
    transformer_block_1 = TransformerBlock(ff_dim, num_heads, ff_dim, rate=dropout_rate)
    x = transformer_block_1(merge)
    transformer_block_2 = TransformerBlock(ff_dim, num_heads, ff_dim, rate=dropout_rate)
    x = transformer_block_2(x)
    transformer_block_3 = TransformerBlock(ff_dim, num_heads, ff_dim, rate=dropout_rate)
    x = transformer_block_3(x)
    # aggregate
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(
        ff_dim, activation="relu", kernel_regularizer=keras.regularizers.L2(5e-3)
    )(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(2, activation="softmax", name="output")(x)
    model = keras.Model(inputs=[input0, input1], outputs=outputs)
    loss_fn = keras.losses.CategoricalCrossentropy(from_logits=False)
    opt = keras.optimizers.Adam(learning_rate=start_lr)
    model.compile(opt, loss=loss_fn, metrics=[keras.metrics.CategoricalAccuracy()])
    return model


def print_model_summary(maxlen=common_folders.MAXLEN):
    """Print model architecture summary and parameter count."""
    model = create_model(maxlen=maxlen)
    print("\n" + "=" * 60)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 60)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    print("=" * 60 + "\n")
    K.clear_session()
    return model.count_params()


def train_atomtype_model(
    train,
    test,
    target,
    num_sets,
    *,
    model_fold: str,
    maxneighbours=common_folders.MAXLEN,
    min_count=None,
    min_num_samples=100,
    start_lr=8e-4,
):
    """
    Function to train atom types in one-vs-all approach
    Num_sets corresponds to the number of epochs trained
    """
    # Use more epochs for atom types with many samples.
    low, up = np.log(5e2), np.log(1e5)
    counts = (np.array(train["targets"]) == target).sum()
    counts_ = min(max(low, np.log(max(counts, 1))), up)
    lamb = (counts_ - low) / (up - low)
    fact = 1 + lamb
    if target == posnil_atmtype:
        num_sets_ = 1
        epochs = num_sets
    else:
        num_sets_ = int(num_sets * fact)
        epochs = 1
    print(f"Training model for {LIGAND_TYPES_WNIL[target]}")
    print(f"Number train samples: {counts}")
    if len(train["distances"]) < min_num_samples:
        return
    # Stage balanced batches separately for each model. Only remove our own files.
    with TemporaryDirectory(dir="npydata") as tmp:
        cache = Path(tmp)
        x1_test, x2_test, y_test, out_dim = load_atomtype_data(
            train,
            test,
            cache,
            maxneighbours,
            num_sets=num_sets_,
            one_vs_all=target,
            min_count=min_count,
        )
        if not out_dim:
            print(f"Insufficient data for {LIGAND_TYPES_WNIL[target]}, skipping.")
            return

        # define model
        model = create_model(start_lr=start_lr)
        # load the initial set of weights from the nil model, if this is available
        nil_path = os.path.join(
            model_fold, f"weights_{LIGAND_TYPES_WNIL[posnil_atmtype]}.h5"
        )
        print("target:", target, posnil_atmtype)
        if (target != posnil_atmtype) and os.path.exists(nil_path):
            model.load_weights(nil_path)
            print("Transferred weights from NIL model")
        print(f"Training {LIGAND_TYPES_WNIL[target]} for {num_sets_} epochs")
        for i in range(num_sets_):
            print("    training epoch", i, flush=True)
            csv_log = CSVLogger(
                f"logs/target_{LIGAND_TYPES_WNIL[target]}_run.csv", append=True
            )
            x1_train = np.load(cache / f"x1_{i}.npy")
            x2_train = np.load(cache / f"x2_{i}.npy")
            y_train = np.load(cache / f"y_{i}.npy")
            callbacks = [csv_log]
            if epochs > 1:
                lr_scheduler = LearningRateScheduler(
                    lambda epoch: cosine_lr_schedule(
                        epoch, base_lr=start_lr, total_epochs=epochs
                    )
                )
                callbacks.append(lr_scheduler)

            model.fit(
                [x1_train, x2_train],
                y_train,
                verbose=2,
                batch_size=32,
                epochs=epochs,
                validation_data=([x1_test, x2_test], y_test),
                callbacks=callbacks,
            )

            if epochs == 1:
                new_lr = cosine_lr_schedule(i, base_lr=start_lr, total_epochs=num_sets_)
                model.optimizer.lr.assign(new_lr)

    model.save_weights(
        os.path.join(model_fold, f"weights_{LIGAND_TYPES_WNIL[target]}.h5")
    )
    y_pred = model.predict([x1_test, x2_test])
    y_test = np.argmax(y_test, axis=1)  # Convert one-hot to index
    y_pred = np.argmax(y_pred, axis=1)
    print(f"{LIGAND_TYPES_WNIL[target]} vs all")
    print(classification_report(y_test, y_pred))
    del model
    K.clear_session()


def train_all_models(
    epochs=20,
    start_lr=8e-4,
    model_fold="model_base",
    suff="",
    min_count=None,
    min_num_samples=100,
    min_positive_samples=100,
):
    """Apply min_num_samples globally and min_positive_samples per ligand type."""
    if min_positive_samples < 1:
        raise ValueError("min_positive_samples must be at least 1")
    model_fold = os.path.join(common_folders.MODEL_FOLD_BASE, model_fold)
    os.makedirs("npydata", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    # Start timing the training process.
    t0 = time.time()
    # Load training and test data. Make sure the pickle files exist.
    with open(f"{common_folders.BASE_FOLD}train_all{suff}.pickle", "rb") as f_train:
        train = pickle.load(f_train)
    with open(f"{common_folders.BASE_FOLD}test_all{suff}.pickle", "rb") as f_test:
        test = pickle.load(f_test)
    if len(train["distances"]) < min_num_samples or not len(test["distances"]):
        raise ValueError(
            f"Expected at least {min_num_samples} training examples and a nonempty test set."
        )

    counts = np.bincount(
        np.asarray(train["targets"]).ravel(), minlength=totalnumbertypes
    )
    eligible = []
    for target in range(posnil_atmtype):
        if counts[target] >= min_positive_samples:
            eligible.append(target)
            continue
        name = LIGAND_TYPES_WNIL[target]
        print(
            f"Skipping {name}: {counts[target]} positive training samples < {min_positive_samples}"
        )
        # Validation and map generation discover classifiers by filename.
        if os.path.isfile(os.path.join(model_fold, f"weights_{name}.h5")):
            raise ValueError(
                f"Found existing weights for skipped type {name} in {model_fold}. "
                "Use a fresh --model_fold to avoid mixing runs."
            )

    os.makedirs(model_fold, exist_ok=True)

    # Print model architecture summary once
    print_model_summary()

    # Initialize the remaining classifiers from the Nil model.
    num_sets = epochs
    print(
        f"Training one-vs-all model for target: {LIGAND_TYPES_WNIL[posnil_atmtype]} (index {posnil_atmtype})"
    )
    train_atomtype_model(
        train,
        test,
        posnil_atmtype,
        5,
        model_fold=model_fold,
        min_count=min_count,
        min_num_samples=min_num_samples,
    )
    for target in eligible:
        print("\n====================================")
        print(
            f"Training one-vs-all model for target: {LIGAND_TYPES_WNIL[target]} (index {target})"
        )
        print("====================================")
        train_atomtype_model(
            train,
            test,
            target,
            num_sets,
            model_fold=model_fold,
            min_num_samples=min_num_samples,
            start_lr=start_lr,
        )

    print(f"Total training time: {time.time() - t0:.2f} seconds")


if __name__ == "__main__":
    train_all_models(epochs=20, suff="", min_num_samples=100)
