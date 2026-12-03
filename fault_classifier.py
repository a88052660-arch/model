"""Training, validation, and prediction logic for the equipment fault app."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = [
    "제품유형",
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
]
CATEGORICAL_COLUMNS = ["제품유형"]
NUMERIC_COLUMNS = FEATURE_COLUMNS[1:]
TARGET_COLUMN = "고장여부"
VALID_PRODUCT_TYPES = {"L", "M", "H"}
FAULT_THRESHOLD = 0.5


def _display_input_value(value: Any) -> str:
    if pd.isna(value) or (isinstance(value, str) and not value.strip()):
        return "빈값"
    return repr(value)


@dataclass
class TrainingResult:
    model: Pipeline
    metrics: dict[str, dict[str, float]]
    confusion: dict[str, np.ndarray]
    counts: dict[str, int]
    training_ranges: dict[str, Any]


def _validate_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("CSV에 예측할 데이터 행이 없습니다.")

    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"필수 입력 열이 없습니다: {', '.join(missing)}")

    data = frame.loc[:, FEATURE_COLUMNS].copy()
    errors: list[str] = []
    total_invalid = 0
    product_types = data["제품유형"].astype("string").str.strip()
    invalid_products = product_types.isna() | ~product_types.isin(VALID_PRODUCT_TYPES)
    total_invalid += int(invalid_products.sum())
    for row_index in data.index[invalid_products][:10]:
        value = frame.loc[row_index, "제품유형"]
        errors.append(
            f"{row_index + 2}행 제품유형: {_display_input_value(value)} (L, M, H 중 하나여야 합니다)"
        )
    data["제품유형"] = product_types

    for column in NUMERIC_COLUMNS:
        original = data[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid = numeric.isna() | ~np.isfinite(numeric.fillna(0))
        total_invalid += int(invalid.sum())
        for row_index in data.index[invalid][:10]:
            errors.append(
                f"{row_index + 2}행 {column}: {_display_input_value(original.loc[row_index])} "
                "(숫자가 필요합니다)"
            )
        data[column] = numeric

    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        remaining = max(0, total_invalid - len(errors))
        if remaining:
            details += f"\n- 그 밖의 오류 {remaining}건"
        raise ValueError(f"입력값을 확인해 주세요. 빈값·잘못된 숫자·제품유형을 수정한 뒤 다시 시도하세요.\n{details}")

    return data.reset_index(drop=True)


def load_training_data(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"학습 CSV를 읽을 수 없습니다: {error}") from error

    data = _validate_feature_frame(frame)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"학습 자료에 필수 정답 열 {TARGET_COLUMN!r}이 없습니다.")
    target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError(f"{TARGET_COLUMN}은 빈값 없이 0 또는 1이어야 합니다.")
    if target.nunique() != 2:
        raise ValueError("학습 자료에는 정상(0)과 고장(1) 사례가 모두 있어야 합니다.")
    return data.assign(**{TARGET_COLUMN: target.astype(int)})


def load_prediction_csv(contents: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_csv(BytesIO(contents), encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"예측 CSV를 읽을 수 없습니다: {error}") from error
    return _validate_feature_frame(frame)


def _classification_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "정확도": float(accuracy_score(actual, predicted)),
        "고장 재현율": float(recall_score(actual, predicted, pos_label=1, zero_division=0)),
        "정밀도": float(precision_score(actual, predicted, pos_label=1, zero_division=0)),
        "F1": float(f1_score(actual, predicted, pos_label=1, zero_division=0)),
    }


def train_and_evaluate(data: pd.DataFrame) -> TrainingResult:
    features = data.loc[:, FEATURE_COLUMNS]
    target = data[TARGET_COLUMN].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("제품유형", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("수치", "passthrough", NUMERIC_COLUMNS),
        ]
    )
    model = Pipeline(
        steps=[
            ("전처리", preprocessor),
            (
                "분류기",
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    predicted = model.predict(x_test)
    baseline = np.zeros(len(y_test), dtype=int)
    model_confusion = confusion_matrix(y_test, predicted, labels=[0, 1])
    baseline_confusion = confusion_matrix(y_test, baseline, labels=[0, 1])

    ranges: dict[str, Any] = {
        column: (float(x_train[column].min()), float(x_train[column].max()))
        for column in NUMERIC_COLUMNS
    }
    ranges["제품유형"] = set(x_train["제품유형"].unique())

    return TrainingResult(
        model=model,
        metrics={
            "학습 모델": _classification_metrics(y_test, predicted),
            "전부 정상 기준": _classification_metrics(y_test, baseline),
        },
        confusion={
            "학습 모델": model_confusion,
            "전부 정상 기준": baseline_confusion,
        },
        counts={
            "학습": len(x_train),
            "평가": len(x_test),
            "놓친 고장": int(model_confusion[1, 0]),
            "오경보": int(model_confusion[0, 1]),
        },
        training_ranges=ranges,
    )


def predict_rows(model: Pipeline, features: pd.DataFrame, training_ranges: dict[str, Any]) -> pd.DataFrame:
    checked = _validate_feature_frame(features)
    classes = list(model.named_steps["분류기"].classes_)
    fault_index = classes.index(1)
    scores = model.predict_proba(checked)[:, fault_index]
    warnings: list[list[str]] = []

    for _, row in checked.iterrows():
        out_of_range: list[str] = []
        if row["제품유형"] not in training_ranges["제품유형"]:
            out_of_range.append("제품유형")
        for column in NUMERIC_COLUMNS:
            minimum, maximum = training_ranges[column]
            if row[column] < minimum or row[column] > maximum:
                out_of_range.append(column)
        warnings.append(out_of_range)

    results = checked.copy()
    results["고장_모델점수"] = scores
    results["분류결과"] = np.where(scores >= FAULT_THRESHOLD, "고장으로 예측", "정상으로 예측")
    results["학습범위이탈"] = ["있음" if items else "없음" for items in warnings]
    results["범위이탈항목"] = [", ".join(items) for items in warnings]
    return results
