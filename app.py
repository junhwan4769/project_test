from flask import Flask, render_template, abort, url_for, request, redirect
import pandas as pd
import io
import base64
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, rc

# 폰트 설정 (Windows 기준)
try:
    font_path = "C:/Windows/Fonts/malgun.ttf"
    font_name = font_manager.FontProperties(fname=font_path).get_name()
    rc('font', family=font_name)
except Exception as e:
    print(f"폰트 로드 오류: {e}. 기본 폰트 사용.")
    rc('font', family='sans-serif')

# 음수 기호 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings(action='ignore')

app = Flask(__name__)

# 데이터 1회 로드
try:
    df = pd.read_csv('data/Road Accident Data (1).csv')
    print("데이터 로드 성공. Accident_Severity 분포:", df['Accident_Severity'].value_counts())
except FileNotFoundError:
    print("오류: 'data/Road Accident Data (1).csv' 파일을 찾을 수 없습니다. 'data/' 폴더에 파일이 있는지 확인하세요.")
    raise
except Exception as e:
    print(f"데이터 로드 중 오류 발생: {e}")
    raise

weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_kor = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]

# 모델 학습
def train_model():
    d = df.copy()
    d["Light_Conditions"] = d["Light_Conditions"].replace({
        "Darkness - lights lit": "Darkness",
        "Darkness - no lighting": "Darkness",
        "Darkness - lighting unknown": "Darkness",
        "Darkness - lights unlit": "Darkness",
    })
    d["Accident_Severity"] = d["Accident_Severity"].replace({"Fetal": "Fatal"})
    
    features = ["Day_of_Week", "Light_Conditions", "Urban_or_Rural_Area", "Weather_Conditions", "Number_of_Vehicles"]
    X = d[features].copy()
    y = d["Accident_Severity"]
    
    # 범주형 변수 인코딩
    encoders = {}
    for col in features:
        if X[col].dtype == "object":
            encoders[col] = LabelEncoder()
            X[col] = encoders[col].fit_transform(X[col].astype(str))
        elif col == "Number_of_Vehicles":
            X[col] = X[col].astype(int)
    
    # 모델 학습
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # 테스트 데이터 예측 분포 출력
    test_pred = model.predict(X_test)
    print("테스트 데이터 예측 분포:", pd.Series(test_pred).value_counts())
    
    return model, encoders, features

model, encoders, model_features = train_model()

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    img = base64.b64encode(buf.getvalue()).decode('utf-8')
    buf.close()
    plt.close(fig)
    return img

# 차트 함수 (모두 포함)
def chart_counts_by_day_of_week():
    d = df[["Day_of_Week"]].copy()
    d["Day_of_Week"] = pd.Categorical(d["Day_of_Week"], categories=weekday_order, ordered=True)
    counts = d.groupby("Day_of_Week", observed=True).size()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", color="#5F6164", ax=ax)
    ax.set_title("요일별 사고 발생 건수")
    ax.set_xlabel("")
    ax.set_xticks(range(len(weekday_kor)))
    ax.set_xticklabels(weekday_kor, rotation=15, ha='center')
    fig.tight_layout()
    return fig_to_base64(fig)

def chart_light_conditions_by_day():
    d = df.copy()
    d["Light_Conditions"] = d["Light_Conditions"].replace({
        "Darkness - lights lit": "Darkness",
        "Darkness - no lighting": "Darkness",
        "Darkness - lighting unknown": "Darkness",
        "Darkness - lights unlit": "Darkness",
    })
    d["Light_Conditions"] = d["Light_Conditions"].replace({"Darkness": "밤", "Daylight": "낮"})
    d["Day_of_Week"] = pd.Categorical(d["Day_of_Week"], categories=weekday_order, ordered=True)
    ct = pd.crosstab(d["Day_of_Week"], d["Light_Conditions"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ct.plot(kind="bar", stacked=False, color=["#979797", "#262323"], width=0.8, ax=ax)
    ax.legend(title="시간대")
    ax.set_title("사고 요일별 시간대")
    ax.set_xlabel("")
    ax.set_xticklabels(weekday_kor, rotation=15, ha='center')
    fig.tight_layout()
    return fig_to_base64(fig)

def chart_accident_severity():
    d = df.copy()
    d["Accident_Severity"] = d["Accident_Severity"].replace({
        "Fetal": "치명상", "Fatal": "치명상", "Slight": "경상", "Serious": "중상"
    })
    s = d["Accident_Severity"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(s.index, s.values, color="#676C6A")
    ax.set_title("부상 심각도")
    fig.tight_layout()
    return fig_to_base64(fig)

def chart_vehicle_category():
    def classify_vehicle(vtype):
        if vtype in ["Car", "Taxi/Private hire car"]:
            return "승용차"
        elif vtype in ["Van / Goods 3.5 tonnes mgw or under", "Goods 7.5 tonnes mgw and over", "Goods over 3.5t. and under 7.5t"]:
            return "화물차"
        elif vtype in ["Motorcycle over 500cc", "Motorcycle 125cc and under", "Motorcycle 50cc and under", "Motorcycle over 125cc and up to 500cc"]:
            return "오토바이"
        elif vtype in ["Bus or coach (17 or more pass seats)", "Minibus (8 - 16 passenger seats)"]:
            return "버스"
        else:
            return "그외"
    d = df.copy()
    d['Vehicle_Category'] = d['Vehicle_Type'].apply(classify_vehicle)
    s = d['Vehicle_Category'].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(s.index, s.values, color="#575E5C")
    ax.set_title('사고 차량 유형')
    plt.setp(ax.get_xticklabels(), ha='center')
    fig.tight_layout()
    return fig_to_base64(fig)

def chart_urban_rural():
    s = df['Urban_or_Rural_Area'].value_counts()
    s.index = s.index.map({'Urban': '도시', 'Rural': '농촌'})
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(s.values, labels=s.index, autopct='%1.1f%%', startangle=90, colors=["#B3C3BF", "#11c44c"])
    ax.set_title('도시 vs 농촌')
    ax.axis('equal')
    fig.tight_layout()
    return fig_to_base64(fig)

def chart_vehicles_grouped():
    def vehicles_category(x):
        if x == 1:
            return '1대'
        elif x == 2:
            return '2대'
        elif x == 3:
            return '3대'
        else:
            return '4대 이상'
    d = df.copy()
    d['Vehicles_Grouped'] = d['Number_of_Vehicles'].apply(vehicles_category)
    s = d['Vehicles_Grouped'].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(s.index.astype(str), s.values, color="#5E6362")
    ax.set_title('사고 발생 시 충돌 차량 수')
    plt.setp(ax.get_xticklabels(), ha='center')
    fig.tight_layout()
    return fig_to_base64(fig)

# 블로그 포스트 메타 (7개 모두 포함)
POSTS = [
    {"slug": "counts-by-day", "title": "요일별 사고 발생 건수", "desc": "어느 요일에 가장 사고가 많이 발생했을까", "builder": chart_counts_by_day_of_week},
    {"slug": "light-by-day", "title": "사고 요일별 시간대", "desc": "낮과 밤", "builder": chart_light_conditions_by_day},
    {"slug": "severity", "title": "부상 심각도", "desc": "경상/중상/치명상", "builder": chart_accident_severity},
    {"slug": "vehicle-category", "title": "사고 차량 유형", "desc": "승용차, 화물차, 오토바이, 버스", "builder": chart_vehicle_category},
    {"slug": "urban-rural", "title": "도시 vs 농촌", "desc": "도시와 농촌의 사고 비율", "builder": chart_urban_rural},
    {"slug": "vehicles-grouped", "title": "사고 발생 시 충돌 차량 수", "desc": "1대, 2대, 3대, 4대 이상", "builder": chart_vehicles_grouped},
]

# 목록
@app.route("/")
def index():
    return render_template("index.html", posts=POSTS)

# 상세
@app.route("/post/<slug>")
def post(slug):
    post = next((p for p in POSTS if p["slug"] == slug), None)
    if not post:
        abort(404)
    try:
        img = post["builder"]()
    except Exception as e:
        print(f"차트 생성 오류: {e}")
        img = ""
    return render_template("post.html", post=post, img=img)

# 예측 기능 (predict 함수 내)
@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    prediction_class = None
    selected_day = request.form.get("day_of_week")
    selected_light = request.form.get("light_conditions")
    selected_area = request.form.get("urban_rural")
    selected_weather = request.form.get("weather_conditions")
    selected_vehicles = request.form.get("number_of_vehicles")

    if request.method == "POST":
        print(f"받은 데이터: {request.form}")  # 디버깅용
        try:
            if any(v is None or v == "" for v in [selected_day, selected_light, selected_area, selected_weather, selected_vehicles]):
                raise ValueError("모든 필드를 입력하세요.")
            
            valid_days = set(weekday_order)
            valid_lights = {"Daylight", "Darkness"}
            valid_areas = {"Urban", "Rural"}
            valid_weathers = set(df['Weather_Conditions'].dropna().unique())
            valid_vehicles = set(df['Number_of_Vehicles'].unique())
            
            if selected_day not in valid_days:
                raise ValueError(f"유효하지 않은 요일: {selected_day}")
            if selected_light not in valid_lights:
                raise ValueError(f"유효하지 않은 시간대: {selected_light}")
            if selected_area not in valid_areas:
                raise ValueError(f"유효하지 않은 지역: {selected_area}")
            if selected_weather not in valid_weathers:
                raise ValueError(f"유효하지 않은 날씨: {selected_weather}")
            if int(selected_vehicles) not in valid_vehicles:
                raise ValueError(f"유효하지 않은 차량 수: {selected_vehicles}")

            input_data = {
                "Day_of_Week": [selected_day],
                "Light_Conditions": [selected_light],
                "Urban_or_Rural_Area": [selected_area],
                "Weather_Conditions": [selected_weather],
                "Number_of_Vehicles": [int(selected_vehicles)]
            }
            input_df = pd.DataFrame(input_data)
            
            for col in model_features:
                if col in encoders:
                    input_df[col] = encoders[col].transform(input_df[col].astype(str))
            
            pred = model.predict(input_df)[0]
            print(f"입력 데이터: {input_data}, 예측: {pred}")  # 디버깅용
            prediction = f"예측 사고 심각도: {pred} (경상: Slight, 중상: Serious, 치명: Fatal)"
            if pred == "Slight":
                prediction_class = "safe"
            elif pred == "Serious":
                prediction_class = "caution"
            else:
                prediction_class = "danger"
        except Exception as e:
            prediction = f"오류: {str(e)}"
            prediction_class = "error"
    
    weather_options = df['Weather_Conditions'].dropna().unique().tolist()
    weather_options_kor = [
        str(w).replace("Fine no high winds", "맑음 (바람 없음)")
              .replace("Raining no high winds", "비 (바람 없음)")
              .replace("Snowing no high winds", "눈 (바람 없음)")
              .replace("Other", "기타")
              .replace("Fine + high winds", "맑음 (강한 바람)")
              .replace("Raining + high winds", "비 (강한 바람)")
              .replace("Snowing + high winds", "눈 (강한 바람)")
              .replace("Fog or mist", "안개 또는 연무")
        for w in weather_options
    ]
    vehicle_options = sorted(df['Number_of_Vehicles'].unique().tolist())
    
    form_options = {
        "days": weekday_order,
        "days_kor": weekday_kor,
        "light_conditions": [{"value": "Daylight", "label": "낮"}, {"value": "Darkness", "label": "밤"}],
        "urban_rural": [{"value": "Urban", "label": "도시"}, {"value": "Rural", "label": "농촌"}],
        "weather_conditions": [{"value": weather_options[i], "label": weather_options_kor[i]} for i in range(len(weather_options))],
        "vehicle_options": [{"value": str(v), "label": str(v) + "대"} for v in vehicle_options]
    }
    return render_template("predict.html", prediction=prediction, prediction_class=prediction_class, form_options=form_options,
                           selected_day=selected_day, selected_light=selected_light, selected_area=selected_area,
                           selected_weather=selected_weather, selected_vehicles=selected_vehicles)

if __name__ == "__main__":
    app.run(port=5000, debug=True)