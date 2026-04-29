import time
import warnings
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")

# ==========================================================
# Paths
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Heart_Disease_Prediction.csv"
MODEL_PATH = BASE_DIR / "heart_disease_13_features_improved.keras"
SCALER_PATH = BASE_DIR / "heart_scaler.pkl"

# ==========================================================
# Configuration
# ==========================================================
TARGET_COLUMN = "Heart Disease"
TEST_SIZE = 0.2
RANDOM_STATE = 42
EPOCHS = 50
BATCH_SIZE = 32

# Expected feature order for the website and model
EXPECTED_FEATURES = [
    "Age",
    "Sex",
    "Chest pain type",
    "BP",
    "Cholesterol",
    "FBS over 120",
    "EKG results",
    "Max HR",
    "Exercise angina",
    "ST depression",
    "Slope of ST",
    "Number of vessels fluro",
    "Thallium"
]


# ==========================================================
# Helpers
# ==========================================================
def find_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return the 13 feature columns in dataset order.
    If expected names exist, use them.
    Otherwise, use all columns except target column.
    """
    if all(col in df.columns for col in EXPECTED_FEATURES):
        return EXPECTED_FEATURES

    feature_cols = [col for col in df.columns if col != TARGET_COLUMN]

    if len(feature_cols) != 13:
        raise ValueError(
            f"Expected 13 feature columns, but found {len(feature_cols)}.\n"
            f"Columns found: {feature_cols}"
        )

    return feature_cols


def split_features_for_cnn(X: np.ndarray) -> list[np.ndarray]:
    """
    Convert shape (N, 13) into a list of 13 arrays, each shaped (N, 1, 1).
    """
    return [X[:, i].reshape(-1, 1, 1) for i in range(X.shape[1])]


def build_cnn_model(num_features: int = 13) -> Model:
    """
    Build the multi-input CNN model.
    """
    input_layers = []
    conv_layers = []

    for i in range(num_features):
        input_layer = Input(shape=(1, 1), name=f"input_feature_{i + 1}")
        conv = Conv1D(filters=32, kernel_size=1, activation="relu")(input_layer)
        pooled = MaxPooling1D(pool_size=1)(conv)
        flattened = Flatten()(pooled)

        input_layers.append(input_layer)
        conv_layers.append(flattened)

    concatenated = concatenate(conv_layers)

    d1 = Dense(256, activation="relu", kernel_regularizer="l2")(concatenated)
    drop1 = Dropout(0.4)(d1)

    d2 = Dense(128, activation="relu", kernel_regularizer="l2")(drop1)
    drop2 = Dropout(0.4)(d2)

    d3 = Dense(64, activation="relu", kernel_regularizer="l2")(drop2)
    drop3 = Dropout(0.3)(d3)

    d4 = Dense(32, activation="relu", kernel_regularizer="l2")(drop3)
    drop4 = Dropout(0.3)(d4)

    output_layer = Dense(1, activation="sigmoid")(drop4)

    model = Model(inputs=input_layers, outputs=output_layer)
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================================
# Main Training Pipeline
# ==========================================================
def main():
    start_time = time.time()
    print("🔄 Step 1: Training 13-feature CNN...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Load dataset
    data = pd.read_csv(DATA_PATH)
    print(f"✅ Dataset loaded: {DATA_PATH}")
    print(f"Dataset shape: {data.shape}")

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found.\n"
            f"Available columns: {list(data.columns)}"
        )

    feature_columns = find_feature_columns(data)
    print("\n📌 Feature columns used:")
    for i, col in enumerate(feature_columns, start=1):
        print(f"{i}. {col}")

    X = data[feature_columns]
    y = data[TARGET_COLUMN].map({"Absence": 0, "Presence": 1})

    if y.isnull().any():
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' contains unexpected values.\n"
            f"Expected only 'Absence' and 'Presence'."
        )

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Scale features using training data only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Save scaler
    with open(SCALER_PATH, "wb") as f:
        pickle.dump({"scaler": scaler}, f)
    print(f"\n✅ Scaler saved: {SCALER_PATH}")

    # SMOTE on training only
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"\n📊 Training shape before SMOTE: {X_train.shape}")
    print(f"📊 Training shape after SMOTE:  {X_train_res.shape}")
    print(f"📊 Test shape:                  {X_test.shape}")

    # Prepare CNN inputs
    X_train_split = split_features_for_cnn(X_train_res)
    X_test_split = split_features_for_cnn(X_test)

    # Build model
    model = build_cnn_model(num_features=13)

    plot_model(
        model,
        to_file=str(BASE_DIR / "cnn_architecture.png"),
        show_shapes=True,
        show_layer_names=True
    )
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # Train
    history = model.fit(
        X_train_split,
        y_train_res,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test_split, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # Plot Accuracy
    plt.figure()
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('CNN Model Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('accuracy_plot.png')

    # Plot Loss
    plt.figure()
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('CNN Model Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_plot.png')

    print("\n📊 Accuracy and Loss graphs saved!")

    # Evaluate
    loss, accuracy = model.evaluate(X_test_split, y_test, verbose=0)
    print(f"\n🏆 Test Accuracy: {accuracy:.4f}")
    print(f"📉 Test Loss: {loss:.4f}")
    # Predict on test set
    y_prob = model.predict(X_test_split, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n📊 CNN CONFUSION MATRIX (Test Set):")
    print(pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Pred_0", "Pred_1"]))

    # Other metrics
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n✅ Precision: {precision:.4f}")
    print(f"✅ Recall:    {recall:.4f}")
    print(f"✅ F1-Score:  {f1:.4f}")

    print("\n📄 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Absence", "Presence"]))

    # Save model
    model.save(MODEL_PATH)
    print(f"✅ Model saved: {MODEL_PATH}")

    elapsed = time.time() - start_time
    print(f"✅ Training completed in {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()