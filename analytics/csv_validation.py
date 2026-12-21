"""CSV parsing + validation for production-result uploads."""

import io

import pandas as pd

REQUIRED_COLUMNS = ["date", "line", "produced_qty", "defect_qty"]
MAX_ERRORS_REPORTED = 20


class CSVValidationError(Exception):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.message = message
        self.details = details or []


def _decode(raw: bytes) -> str:
    # 먼저 utf-8로 시도, 실패 시 cp949로 읽습니다.
    for enc in ("utf-8-sig", "cp949"):  # cp949: Excel-saved Korean CSVs
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise CSVValidationError("파일 인코딩을 읽을 수 없습니다 (UTF-8 또는 CP949 필요).")


def parse_and_validate(raw: bytes) -> pd.DataFrame:
    """Return a clean DataFrame with REQUIRED_COLUMNS, or raise CSVValidationError."""
    text = _decode(raw)
    try:
        # dtype=str : 전부 문자열로 읽음.
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise CSVValidationError(f"CSV 형식이 올바르지 않습니다: {exc}")

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise CSVValidationError(
            "필수 컬럼이 없습니다.",
            [
                {
                    "missing_columns": missing,
                    "required_columns": REQUIRED_COLUMNS,
                    "found_columns": list(df.columns),
                }
            ],
        )
    if df.empty:
        raise CSVValidationError("데이터 행이 없습니다.")

    df = df[REQUIRED_COLUMNS].apply(lambda s: s.str.strip())
    row_no = df.index + 2  # +1 for header, +1 for 1-based numbering
    errors = []

    def flag(mask, field, msg):
        for n in row_no[mask]:
            errors.append({"row": int(n), "field": field, "error": msg})

    # eroors="coerce" : 변환 실패 시 값을 NaN으로 바꿈. 이 NaN을 .isna()로 체크하여 오류 행으로 표시하는 방식
    dates = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    flag(dates.isna(), "date", "YYYY-MM-DD 형식의 날짜여야 합니다.")
    flag(df["line"] == "", "line", "라인명이 비어 있습니다.")
    flag(df["line"].str.len() > 50, "line", "라인명은 50자 이하여야 합니다.")

    nums = {}
    for col in ("produced_qty", "defect_qty"):
        n = pd.to_numeric(df[col], errors="coerce")
        bad = n.isna() | (n < 0) | (n % 1 != 0)
        flag(bad, col, "0 이상의 정수여야 합니다.")
        nums[col] = n
    flag(
        (nums["defect_qty"] > nums["produced_qty"]),
        "defect_qty",
        "defect_qty가 produced_qty보다 클 수 없습니다.",
    )

    if errors:
        errors.sort(key=lambda e: e["row"])
        raise CSVValidationError(
            f"{len(errors)}개의 유효하지 않은 값이 있습니다.",
            errors[:MAX_ERRORS_REPORTED],
        )

    out = pd.DataFrame(
        {
            "date": dates.dt.date,
            "line": df["line"],
            "produced_qty": nums["produced_qty"].astype(int),
            "defect_qty": nums["defect_qty"].astype(int),
        }
    )
    return out
