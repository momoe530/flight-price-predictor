from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "flight_price_model.pkl"
DATA_PATH = BASE_DIR / "dataset" / "Clean_Dataset.csv"


# 저장된 예측 모델을 불러옵니다.
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


# 입력한 항공편의 예상 가격을 계산합니다.
def predict_single_price(model, sample: dict) -> float:
    df_input = pd.DataFrame([sample])
    return float(model.predict(df_input)[0])


# 출발까지 남은 일수별 예상 가격을 계산합니다.
def predict_by_days_left(model, base_sample: dict, days_list: list[int]) -> pd.DataFrame:
    rows = []
    for d in days_list:
        row = dict(base_sample)
        row["days_left"] = d
        rows.append(row)
    df_days = pd.DataFrame(rows)
    df_days["predicted_price"] = model.predict(df_days)
    return df_days[["days_left", "duration", "predicted_price"]]


# 항공사별 예상 가격을 비교합니다.
def compare_airlines(model, base_sample: dict, airlines: list[str]) -> pd.DataFrame:
    rows = []
    for airline in airlines:
        row = dict(base_sample)
        row["airline"] = airline
        rows.append(row)
    df_airlines = pd.DataFrame(rows)
    df_airlines["predicted_price"] = model.predict(df_airlines)
    return df_airlines[["airline", "predicted_price"]].sort_values("predicted_price")


# 모델을 실행하고 세 가지 예측 결과를 출력합니다.
def main():
    model = load_model()
    df_sample = pd.read_csv(DATA_PATH, nrows=200)
    airlines = sorted(df_sample["airline"].dropna().unique().tolist())

    sample_flight = {
        "airline": "Vistara",
        "source_city": "Delhi",
        "destination_city": "Mumbai",
        "departure_time": "Morning",
        "arrival_time": "Afternoon",
        "stops": "zero",
        "class": "Economy",
        "duration": 2.25,
        "days_left": 15,
    }

    print("가격 단위: 인도 루피(INR, ₹)")
    print("=== [기능 1] 단일 항공권 예상 가격 ===")
    single_price = predict_single_price(model, sample_flight)
    print(f"예상 가격 (INR): ₹{single_price:,.2f}")

    print("\n=== [기능 2] 남은 일수(days_left)별 예상 가격 추이 ===")
    days_df = predict_by_days_left(model, sample_flight, [1, 3, 7, 15, 30, 45])
    days_display = days_df.rename(columns={"predicted_price": "예상 가격 (INR)"}).copy()
    days_display["예상 가격 (INR)"] = days_display["예상 가격 (INR)"].map(
        lambda price: f"₹{price:,.2f}"
    )
    print(days_display.to_string(index=False))

    print("\n=== [기능 3] 항공사별 예상 가격 비교 ===")
    airline_df = compare_airlines(model, sample_flight, airlines)
    airline_display = airline_df.rename(columns={"predicted_price": "예상 가격 (INR)"}).copy()
    airline_display["예상 가격 (INR)"] = airline_display["예상 가격 (INR)"].map(
        lambda price: f"₹{price:,.2f}"
    )
    print(airline_display.to_string(index=False))


if __name__ == "__main__":
    main()