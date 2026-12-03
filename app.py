from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from fault_classifier import (
    FEATURE_COLUMNS,
    FAULT_THRESHOLD,
    TARGET_COLUMN,
    load_prediction_csv,
    load_training_data,
    predict_rows,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
TRAINING_PATH = BASE_DIR / "설비_학습용.csv"

st.set_page_config(page_title="설비 고장 분류 앱", page_icon="🛠️", layout="wide")
st.title("설비 고장 분류 앱")
st.caption("입력 조건을 바탕으로 정상/고장을 분류합니다. 자동 조치나 고장까지 남은 시간 예측은 하지 않습니다.")


def clear_prediction_state() -> None:
    for key in ("training_result", "direct_prediction", "batch_prediction", "batch_error"):
        st.session_state.pop(key, None)


try:
    training_bytes = TRAINING_PATH.read_bytes()
    training_data = load_training_data(TRAINING_PATH)
except (OSError, ValueError) as error:
    st.error(f"학습 자료를 불러오지 못했습니다: {error}")
    st.stop()

training_fingerprint = hashlib.sha256(training_bytes).hexdigest()
previous_training_fingerprint = st.session_state.get("training_fingerprint")
if previous_training_fingerprint != training_fingerprint:
    clear_prediction_state()
    st.session_state["training_fingerprint"] = training_fingerprint

st.subheader("1. 학습 자료")
counts = training_data[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
count_columns = st.columns(2)
count_columns[0].metric("정상 (0)", f"{counts[0]:,}건")
count_columns[1].metric("고장 (1)", f"{counts[1]:,}건")
st.dataframe(training_data, use_container_width=True, hide_index=True, height=280)

if st.button("모델 학습하기", type="primary"):
    try:
        st.session_state["training_result"] = train_and_evaluate(training_data)
        st.session_state.pop("direct_prediction", None)
        st.session_state.pop("batch_prediction", None)
        st.session_state.pop("batch_error", None)
    except (ValueError, RuntimeError) as error:
        st.error(f"모델을 학습하지 못했습니다: {error}")

training_result = st.session_state.get("training_result")
if training_result is None:
    st.info("예측을 시작하려면 먼저 ‘모델 학습하기’를 누르세요.")
    st.button("직접 입력 예측", disabled=True)
    st.button("새 CSV 예측", disabled=True)
    st.stop()

st.subheader("2. 별도 평가 결과")
st.caption(
    f"전체 자료를 학습 80% ({training_result.counts['학습']:,}건), "
    f"평가 20% ({training_result.counts['평가']:,}건)으로 나눴습니다. "
    "층화 분할과 random_state=42를 사용했습니다."
)
metric_rows = [
    {"평가 방식": name, **metrics}
    for name, metrics in training_result.metrics.items()
]
st.dataframe(pd.DataFrame(metric_rows).set_index("평가 방식"), use_container_width=True)

matrix_columns = st.columns(2)
for column, name in zip(matrix_columns, ("학습 모델", "전부 정상 기준")):
    tn, fp, fn, tp = training_result.confusion[name].ravel()
    column.markdown(f"**{name} 혼동표**")
    column.dataframe(
        pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["실제 정상", "실제 고장"],
            columns=["정상 예측", "고장 예측"],
        ),
        use_container_width=True,
    )
st.warning(
    f"평가 자료에서 고장 {training_result.counts['놓친 고장']}건을 놓쳤고 "
    f"정상 {training_result.counts['오경보']}건을 고장으로 오경보했습니다. "
    "‘전부 정상 기준’은 모든 사례를 정상으로 예측한 비교 기준이며, 고장을 찾지 못합니다."
)

st.subheader("3. 예측")
st.caption("모델 점수는 결정나무가 산출한 점수이며, 검증된 실제 고장 확률이 아닙니다.")

with st.expander("학습에 사용된 입력 범위 보기"):
    range_rows = []
    for feature in FEATURE_COLUMNS:
        allowed = training_result.training_ranges[feature]
        if feature == "제품유형":
            description = ", ".join(sorted(allowed))
        else:
            description = f"{allowed[0]:g} ~ {allowed[1]:g}"
        range_rows.append({"입력": feature, "학습 범위": description})
    st.dataframe(pd.DataFrame(range_rows), use_container_width=True, hide_index=True)

with st.form("direct_prediction_form"):
    st.markdown("#### 조건을 직접 입력")
    input_columns = st.columns(3)
    input_values: dict[str, object] = {}
    input_values["제품유형"] = input_columns[0].selectbox("제품유형", ["L", "M", "H"])
    for index, feature in enumerate(FEATURE_COLUMNS[1:]):
        median = float(training_data[feature].median())
        step = 1.0 if feature in ("회전속도_rpm", "공구사용시간_min") else 0.1
        input_values[feature] = input_columns[index % 3].number_input(
            feature,
            value=median,
            step=step,
            format="%.1f" if step < 1 else "%.0f",
        )
    submit_direct = st.form_submit_button("직접 입력 예측", type="primary")

if submit_direct:
    one_row = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
    st.session_state["direct_prediction"] = predict_rows(
        training_result.model, one_row, training_result.training_ranges
    )

direct_result = st.session_state.get("direct_prediction")
if direct_result is not None:
    st.markdown("#### 직접 입력 결과")
    st.dataframe(direct_result, use_container_width=True, hide_index=True)
    if direct_result.iloc[0]["학습범위이탈"] == "있음":
        st.warning(f"학습 범위를 벗어난 입력: {direct_result.iloc[0]['범위이탈항목']}")
    st.download_button(
        "직접 입력 결과 CSV 다운로드",
        data=direct_result.to_csv(index=False).encode("utf-8-sig"),
        file_name="직접입력_예측결과.csv",
        mime="text/csv",
    )
    st.bar_chart(
        pd.DataFrame(
            {"고장 모델 점수": [direct_result.iloc[0]["고장_모델점수"]], "판정 기준": [FAULT_THRESHOLD]},
            index=["입력 사례"],
        )
    )

st.markdown("#### 새 CSV 일괄 예측")
uploaded_file = st.file_uploader("예측할 CSV 파일 선택", type=["csv"], key="prediction_upload")
upload_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
upload_fingerprint = hashlib.sha256(upload_bytes).hexdigest() if upload_bytes is not None else None
if "prediction_upload_fingerprint" in st.session_state:
    if st.session_state["prediction_upload_fingerprint"] != upload_fingerprint:
        st.session_state.pop("batch_prediction", None)
        st.session_state.pop("batch_error", None)
st.session_state["prediction_upload_fingerprint"] = upload_fingerprint

if st.button("새 CSV 예측", type="secondary", disabled=upload_bytes is None):
    try:
        prediction_features = load_prediction_csv(upload_bytes)
        st.session_state["batch_prediction"] = predict_rows(
            training_result.model, prediction_features, training_result.training_ranges
        )
        st.session_state.pop("batch_error", None)
    except ValueError as error:
        st.session_state.pop("batch_prediction", None)
        st.session_state["batch_error"] = str(error)

if st.session_state.get("batch_error"):
    st.error(st.session_state["batch_error"])

batch_result = st.session_state.get("batch_prediction")
if batch_result is not None:
    st.markdown("#### 일괄 예측 결과")
    st.dataframe(batch_result, use_container_width=True, hide_index=True)
    fault_count = int((batch_result["분류결과"] == "고장으로 예측").sum())
    normal_count = len(batch_result) - fault_count
    chart_columns = st.columns(2)
    chart_columns[0].bar_chart(pd.Series({"정상 예측": normal_count, "고장 예측": fault_count}))
    chart_columns[1].bar_chart(batch_result["고장_모델점수"].reset_index(drop=True))
    out_of_range_count = int((batch_result["학습범위이탈"] == "있음").sum())
    if out_of_range_count:
        st.warning(f"{out_of_range_count}건이 학습 입력 범위를 벗어났습니다. 결과 해석에 주의하세요.")
    st.download_button(
        "예측 결과 CSV 다운로드",
        data=batch_result.to_csv(index=False).encode("utf-8-sig"),
        file_name="설비_고장분류_예측결과.csv",
        mime="text/csv",
    )

st.caption("예측 결과는 참고용 분류입니다. 실제 설비 운영 판단이나 자동 조치에 사용하지 마세요.")
