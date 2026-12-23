"""
Standalone training script for Cats vs Dogs image classification
using MobileNetV2 transfer learning with ImageNet pretrained weights.

Validates every image with Pillow (Image.verify() + Image.load()),
skips corrupted/truncated/unsupported files, converts all valid images
into clean RGB JPEGs in a temporary directory, and trains on those JPEGs.

Expected dataset structure (Kaggle Cats vs Dogs / PetImages):
    data_dir/
        Cat/
            *.jpg
        Dog/
            *.jpg
"""

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageFile, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf

# Strictly reject truncated images during validation
ImageFile.LOAD_TRUNCATED_IMAGES = False

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ["Cat", "Dog"]  # 0 -> Cat, 1 -> Dog


def validate_and_convert_to_jpeg(src_path: Path, dst_path: Path) -> bool:
    """
    Fully validate an image using Image.verify() and Image.load(),
    then save it as a clean RGB JPEG at dst_path.
    Returns True if valid and converted, False otherwise.
    """
    try:
        with Image.open(src_path) as img:
            img.verify()

        with Image.open(src_path) as img:
            img.load()
            if img.size[0] <= 0 or img.size[1] <= 0:
                return False
            rgb_img = img.convert("RGB")
            rgb_img.save(dst_path, format="JPEG", quality=95)
        return True
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError):
        if dst_path.exists():
            dst_path.unlink(missing_ok=True)
        return False


def prepare_clean_dataset(data_dir: Path, clean_dir: Path):
    """
    Inspect every file in Cat/ and Dog/ folders, convert valid images to
    clean RGB JPEGs inside clean_dir, and return shuffled (path, label) pairs.
    """
    samples = []
    total_inspected = 0
    skipped = 0

    print(f"Validating and converting dataset from {data_dir} -> {clean_dir}...")

    for label_idx, class_name in enumerate(CLASS_NAMES):
        candidates = [
            data_dir / class_name,
            data_dir / class_name.lower(),
            data_dir / f"{class_name.lower()}s",
        ]
        class_dir = next((p for p in candidates if p.is_dir()), None)
        if class_dir is None:
            raise FileNotFoundError(
                f"Could not find directory for class '{class_name}' inside {data_dir}"
            )

        out_class_dir = clean_dir / class_name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        valid_count = 0
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            total_inspected += 1
            dst_path = out_class_dir / f"{class_name.lower()}_{valid_count:06d}.jpg"
            if validate_and_convert_to_jpeg(file_path, dst_path):
                samples.append((str(dst_path), label_idx))
                valid_count += 1
            else:
                skipped += 1

        print(f"  Class '{class_name}': {valid_count} valid RGB JPEGs ready.")

    if not samples:
        raise ValueError(f"No valid images found in {data_dir}")

    print(
        f"Dataset validation complete: {total_inspected} inspected, "
        f"{len(samples)} valid JPEGs created, {skipped} corrupted/unsupported skipped."
    )
    random.Random(SEED).shuffle(samples)
    return samples


def split_samples(samples, train_ratio=0.70, val_ratio=0.15):
    """Split samples into 70% train, 15% validation, and 15% test sets."""
    total = len(samples)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_samples = samples[:train_end]
    val_samples = samples[train_end:val_end]
    test_samples = samples[val_end:]

    print(
        f"Dataset split (70/15/15) -> Train: {len(train_samples)}, "
        f"Val: {len(val_samples)}, Test: {len(test_samples)}"
    )
    return train_samples, val_samples, test_samples


def load_and_preprocess_jpeg(path, label):
    """Load a cleaned RGB JPEG file and resize it for MobileNetV2."""
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image_bytes, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)
    return image, tf.cast(label, tf.float32)


def make_dataset(samples, shuffle=False, batch_size=BATCH_SIZE):
    """Build a batched, prefetched tf.data.Dataset from cleaned JPEG paths."""
    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(samples), seed=SEED)
    ds = ds.map(load_and_preprocess_jpeg, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model():
    """Create a MobileNetV2 transfer learning model with data augmentation."""
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs, name="cats_vs_dogs_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model, test_ds):
    """Evaluate the trained model on the test set with accuracy, precision, recall, and F1."""
    y_true = []
    y_prob = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).ravel()
        y_prob.extend(preds.tolist())
        y_true.extend(labels.numpy().astype(int).tolist())

    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("\n--- Test Set Evaluation ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))


def main():
    parser = argparse.ArgumentParser(
        description="Train a MobileNetV2 Cats vs Dogs classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to dataset directory containing Cat/ and Dog/ folders.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("model", "cats_vs_dogs_mobilenetv2.keras"),
        help="Path to save the trained Keras model.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from --output if it already exists.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate entire dataset into a temporary clean JPEG directory before training
    with tempfile.TemporaryDirectory(prefix="cats_vs_dogs_clean_") as tmp_dir:
        clean_dir = Path(tmp_dir)
        samples = prepare_clean_dataset(data_dir, clean_dir)
        train_samples, val_samples, test_samples = split_samples(samples)

        train_ds = make_dataset(train_samples, shuffle=True, batch_size=args.batch_size)
        val_ds = make_dataset(val_samples, shuffle=False, batch_size=args.batch_size)
        test_ds = make_dataset(test_samples, shuffle=False, batch_size=args.batch_size)

        if args.resume and output_path.exists():
            print(f"\nResuming training from existing model: {output_path}")
            model = tf.keras.models.load_model(output_path)
        else:
            model = build_model()

        model.summary()

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(output_path),
                monitor="val_loss",
                save_best_only=True,
            ),
        ]

        print("\nStarting training...")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=1,
        )

        model.save(output_path)
        class_names_path = output_path.parent / "class_names.json"
        class_names_path.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")
        print(f"\nModel saved to {output_path}")

        evaluate_model(model, test_ds)


if __name__ == "__main__":
    main()
