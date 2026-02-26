"""
GCC SMART CITY & INFRASTRUCTURE AI — 10 Model Mega Batch | AgenThink | Kuwait City
1. Traffic Flow Prediction (regression)
2. Smart Grid Load Forecasting (regression)
3. Water Network Leak Detection (classification)
4. Waste Collection Optimization (regression)
5. Public Safety Incident Prediction (classification)
6. Air Quality Index Forecasting (regression)
7. Smart Parking Demand (regression)
8. Infrastructure Maintenance Risk (classification)
9. Emergency Response Time (regression)
10. Smart Building Energy (regression)
"""
import numpy as np, pandas as pd, matplotlib, warnings, json, os, joblib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
warnings.filterwarnings('ignore'); np.random.seed(42)

OUT="/home/claude/gcc_smartcity_ai"; os.makedirs(OUT, exist_ok=True)
DARK="#0A0E1A"; GOLD="#C9A84C"; TEAL="#2DD4BF"; GREEN="#34D399"
RED="#F87171"; BLUE="#60A5FA"; PURPLE="#A78BFA"; WHITE="#F9FAFB"
ORANGE="#FB923C"; CYAN="#67E8F9"

print("="*65+"\n  GCC SMART CITY & INFRASTRUCTURE AI\n  AgenThink | Kuwait City\n"+"="*65)

def automl_reg(X_tr, y_tr, name):
    cands = {
        "RandomForest": RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=80, max_depth=4, learning_rate=0.1, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "Ridge": Ridge(alpha=10.0),
        "DecisionTree": DecisionTreeRegressor(max_depth=8, random_state=42),
    }
    best_name, best_model, best_sc = "RF", None, -np.inf; all_sc = {}
    for n, m in cands.items():
        try:
            sc = float(cross_val_score(m, X_tr, y_tr, cv=3, scoring="r2", n_jobs=-1).mean())
            all_sc[n] = round(sc, 4)
            if sc > best_sc: best_sc, best_name, best_model = sc, n, m
        except: pass
    if best_model is None: best_model = RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1)
    best_model.fit(X_tr, y_tr)
    print(f"  [{name}] best={best_name} CV-R²={best_sc:.3f}")
    return best_model, best_name, float(best_sc), all_sc

def automl_clf(X_tr, y_tr, name):
    cands = {
        "RandomForest": RandomForestClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=80, max_depth=4, learning_rate=0.1, random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1),
        "LogisticRegression": LogisticRegression(max_iter=300, random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=8, random_state=42),
    }
    best_name, best_model, best_sc = "RF", None, -np.inf; all_sc = {}
    for n, m in cands.items():
        try:
            sc = float(cross_val_score(m, X_tr, y_tr, cv=3, scoring="accuracy", n_jobs=-1).mean())
            all_sc[n] = round(sc, 4)
            if sc > best_sc: best_sc, best_name, best_model = sc, n, m
        except: pass
    if best_model is None: best_model = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)
    best_model.fit(X_tr, y_tr)
    print(f"  [{name}] best={best_name} CV-Acc={best_sc:.3f}")
    return best_model, best_name, float(best_sc), all_sc

def feat_imp(model, features):
    try: imp = model.feature_importances_
    except:
        try: imp = np.abs(model.coef_).flatten(); imp = imp / (imp.sum() + 1e-9)
        except: return {}
    return dict(zip(features, np.round(imp.tolist(), 4)))

results = {}; models = {}; N = 12000

# 1. Traffic Flow
print("\n[1/10] Traffic Flow Prediction")
hour = np.random.randint(0, 24, N)
day_of_week = np.random.randint(0, 7, N)
temp = np.random.choice([22, 28, 35, 40, 44, 46], N)
rain = np.random.binomial(1, 0.03, N)
sandstorm = np.random.binomial(1, 0.05, N)
is_ramadan = np.random.binomial(1, 0.08, N)
is_eid = np.random.binomial(1, 0.04, N)
school_day = np.random.binomial(1, 0.60, N)
prayer_time = np.random.binomial(1, 0.20, N)
accident = np.random.binomial(1, 0.05, N)
road_work = np.random.binomial(1, 0.08, N)
pop_zone = np.random.choice([1, 2, 3, 4, 5], N)
signal_phase = np.random.randint(30, 120, N)
merge_lanes = np.random.randint(1, 5, N)
holiday = np.random.binomial(1, 0.12, N)
peak = ((hour > 7) & (hour < 9)) | ((hour > 16) & (hour < 19))

traffic_volume = (
    peak.astype(int) * 400 + sandstorm * 500 + rain * 300
    + accident * 600 + road_work * 350 - is_ramadan * 100
    + prayer_time * (-150) + pop_zone * 50 + temp / 2
    + np.random.normal(800, 100, N)
).clip(50, 3000)

feats1 = ["hour", "day_of_week", "temp", "rain", "sandstorm", "is_ramadan", "is_eid",
          "school_day", "prayer_time", "accident", "road_work", "pop_zone",
          "signal_phase", "merge_lanes", "holiday", "peak"]
X1 = np.column_stack([hour, day_of_week, temp, rain, sandstorm, is_ramadan, is_eid,
                       school_day, prayer_time, accident, road_work, pop_zone,
                       signal_phase, merge_lanes, holiday, peak.astype(int)])
y1 = traffic_volume
X1tr, X1te, y1tr, y1te = train_test_split(X1, y1, test_size=0.2, random_state=42)
m1, m1n, m1cv, m1a = automl_reg(X1tr, y1tr, "Traffic Flow")
y1p = m1.predict(X1te)
results["traffic_flow"] = {"type": "regression", "task": "Traffic Flow Prediction",
    "best_algo": m1n, "cv_r2": m1cv, "test_r2": round(float(r2_score(y1te, y1p)), 4),
    "test_mae": round(float(mean_absolute_error(y1te, y1p)), 4), "all_scores": m1a,
    "features": feats1, "feature_importance": feat_imp(m1, feats1),
    "gcc_note": "Prayer time dips & Ramadan night traffic surges unique to Kuwait City roads"}
models["traffic_flow"] = m1

# 2. Smart Grid Load
print("\n[2/10] Smart Grid Load Forecasting")
hour2 = np.random.randint(0, 24, N)
temp2 = np.random.choice([22, 28, 35, 40, 44, 46], N)
humidity2 = np.random.uniform(20, 80, N)
is_summer = np.random.binomial(1, 0.33, N)
is_ramadan2 = np.random.binomial(1, 0.08, N)
is_eid2 = np.random.binomial(1, 0.04, N)
pop2 = np.random.lognormal(4.5, 0.5, N).clip(50, 2000)
prev_hour_load = np.random.normal(3000, 500, N).clip(500, 8000)
solar_rad = np.random.uniform(0, 900, N)
ev_pct = np.random.beta(1, 10, N)
industry_load = np.random.beta(3, 4, N)
desalination_load = np.random.beta(4, 3, N)
smart_meter_pct = np.random.beta(4, 3, N)
ac_setpoint = np.random.normal(20, 2, N).clip(16, 26)
grid_load = (
    prev_hour_load * 0.5 + (temp2 - 20).clip(0) * 50 + is_summer * 500
    - solar_rad * 0.5 + pop2 * 0.5 + industry_load * 1000 + desalination_load * 800
    + (hour2 == 14).astype(int) * 300 + is_ramadan2 * (-200)
    + (hour2 >= 22).astype(int) * is_ramadan2 * 300 + np.random.normal(0, 100, N)
).clip(500, 8000)

feats2 = ["hour", "temp", "humidity", "is_summer", "is_ramadan", "is_eid", "population_k",
          "prev_hour_load", "solar_rad", "ev_pct", "industry_load", "desalination_load",
          "smart_meter_pct", "ac_setpoint"]
X2 = np.column_stack([hour2, temp2, humidity2, is_summer, is_ramadan2, is_eid2, pop2,
                       prev_hour_load, solar_rad, ev_pct, industry_load, desalination_load,
                       smart_meter_pct, ac_setpoint])
y2 = grid_load
X2tr, X2te, y2tr, y2te = train_test_split(X2, y2, test_size=0.2, random_state=42)
m2, m2n, m2cv, m2a = automl_reg(X2tr, y2tr, "Grid Load")
y2p = m2.predict(X2te)
results["grid_load"] = {"type": "regression", "task": "Smart Grid Load Forecasting",
    "best_algo": m2n, "cv_r2": m2cv, "test_r2": round(float(r2_score(y2te, y2p)), 4),
    "test_mae": round(float(mean_absolute_error(y2te, y2p)), 4), "all_scores": m2a,
    "features": feats2, "feature_importance": feat_imp(m2, feats2),
    "gcc_note": "Desalination & AC account for 70% of Kuwait grid load"}
models["grid_load"] = m2

# 3. Water Leak Detection
print("\n[3/10] Water Network Leak Detection")
pressure = np.random.normal(4, 1, N).clip(1, 10)
pipe_age = np.random.exponential(20, N).clip(0, 60)
material = np.random.choice([1, 2, 3, 4], N)
soil_type = np.random.choice([1, 2, 3, 4, 5], N)
temp3 = np.random.choice([22, 28, 35, 40, 44, 46], N)
prev_leak = np.random.binomial(1, 0.15, N)
flow_anomaly = np.random.binomial(1, 0.18, N)
pressure_drop = np.random.binomial(1, 0.12, N)
night_flow_ratio = np.random.beta(2, 6, N)
days_since_repair = np.random.exponential(365, N).clip(0, 3650)
corrosion_idx = np.random.beta(3, 5, N)
pipe_depth_m = np.random.uniform(0.5, 3, N)
joint_type = np.random.choice([1, 2, 3], N)
vibration = np.random.beta(1, 8, N)
salinity_soil = np.random.beta(4, 3, N)

leak_risk = (prev_leak * 3 + flow_anomaly * 3 + pressure_drop * 2
             + (pipe_age > 40).astype(int) * 2 + corrosion_idx * 2
             + night_flow_ratio * 3 + (material == 1).astype(int) * 1
             + salinity_soil * 2 + np.random.exponential(0.3, N))
y3 = (leak_risk >= np.quantile(leak_risk, 0.82)).astype(int)

feats3 = ["pressure", "pipe_age", "material", "soil_type", "temp", "prev_leak",
          "flow_anomaly", "pressure_drop", "night_flow", "days_since_repair",
          "corrosion_idx", "pipe_depth", "joint_type", "vibration", "salinity_soil"]
X3 = np.column_stack([pressure, pipe_age, material, soil_type, temp3, prev_leak,
                       flow_anomaly, pressure_drop, night_flow_ratio, days_since_repair,
                       corrosion_idx, pipe_depth_m, joint_type, vibration, salinity_soil])
X3tr, X3te, y3tr, y3te = train_test_split(X3, y3, test_size=0.2, random_state=42)
m3, m3n, m3cv, m3a = automl_clf(X3tr, y3tr, "Water Leak")
y3p = m3.predict(X3te)
results["water_leak"] = {"type": "classification", "task": "Water Network Leak Detection",
    "best_algo": m3n, "cv_acc": m3cv, "test_acc": round(float(accuracy_score(y3te, y3p)), 4),
    "all_scores": m3a, "features": feats3, "feature_importance": feat_imp(m3, feats3),
    "gcc_note": "Saline coastal soil & desalinated water chemistry accelerate pipe corrosion"}
models["water_leak"] = m3

# 4. Waste Collection
print("\n[4/10] Waste Collection Optimization")
zone = np.random.randint(1, 7, N)
day4 = np.random.randint(0, 7, N)
pop4 = np.random.lognormal(3, 0.8, N).clip(100, 5000)
bin_fill = np.random.beta(5, 2, N)
temp4 = np.random.choice([22, 28, 35, 40, 44, 46], N)
is_ramadan4 = np.random.binomial(1, 0.08, N)
is_eid4 = np.random.binomial(1, 0.04, N)
last_collect = np.random.randint(1, 7, N)
commercial_pct = np.random.beta(3, 4, N)
hospital_nearby = np.random.binomial(1, 0.10, N)
hotel_nearby = np.random.binomial(1, 0.12, N)
recycling_rate = np.random.beta(1, 8, N)
smart_bin = np.random.binomial(1, 0.25, N)
food_waste_pct = np.random.beta(4, 3, N)

waste_kg = (bin_fill * 100 + pop4 / 10 + last_collect * 10 + is_eid4 * pop4 * 0.05
            + is_ramadan4 * pop4 * 0.02 + commercial_pct * 50 + hotel_nearby * 30
            - smart_bin * 20 + temp4 / 5 + np.random.normal(0, 5, N)).clip(5, 500)

feats4 = ["zone", "day_of_week", "population", "bin_fill_pct", "temp", "is_ramadan",
          "is_eid", "days_since_last_collect", "commercial_pct", "hospital_nearby",
          "hotel_nearby", "recycling_rate", "smart_bin", "food_waste_pct"]
X4 = np.column_stack([zone, day4, pop4, bin_fill, temp4, is_ramadan4, is_eid4,
                       last_collect, commercial_pct, hospital_nearby, hotel_nearby,
                       recycling_rate, smart_bin, food_waste_pct])
y4 = waste_kg
X4tr, X4te, y4tr, y4te = train_test_split(X4, y4, test_size=0.2, random_state=42)
m4, m4n, m4cv, m4a = automl_reg(X4tr, y4tr, "Waste Collection")
y4p = m4.predict(X4te)
results["waste_collection"] = {"type": "regression", "task": "Waste Collection Optimization",
    "best_algo": m4n, "cv_r2": m4cv, "test_r2": round(float(r2_score(y4te, y4p)), 4),
    "test_mae": round(float(mean_absolute_error(y4te, y4p)), 4), "all_scores": m4a,
    "features": feats4, "feature_importance": feat_imp(m4, feats4),
    "gcc_note": "Eid Al-Adha waste surges 80% — Kuwait generates 1.4kg/person/day"}
models["waste_collection"] = m4

# 5. Public Safety Incident
print("\n[5/10] Public Safety Incident Prediction")
hr5 = np.random.randint(0, 24, N)
dw5 = np.random.randint(0, 7, N)
temp5 = np.random.choice([22, 28, 35, 40, 44, 46], N)
is_ram5 = np.random.binomial(1, 0.08, N)
is_eid5 = np.random.binomial(1, 0.04, N)
crowd_density = np.random.choice([1, 2, 3, 4, 5], N)
outdoor_event = np.random.binomial(1, 0.15, N)
night_flag = ((hr5 < 4) | (hr5 > 22)).astype(int)
prev_incident = np.random.binomial(1, 0.12, N)
expat_dense_area = np.random.binomial(1, 0.55, N)
patrol_density = np.random.choice([1, 2, 3, 4, 5], N)
cctv_coverage = np.random.beta(5, 2, N)
heat_stress = (temp5 > 42).astype(int)
economic_stress = np.random.beta(2, 6, N)
road_rage_idx = np.random.beta(2, 6, N)

inc_risk = (prev_incident * 2 + (crowd_density > 4).astype(int) * 1.5 + night_flag * 1
            + is_eid5 * 1.5 + heat_stress * 1 + (patrol_density < 2).astype(int) * 1.5
            + (cctv_coverage < 0.3).astype(int) * 1 + road_rage_idx * 1
            + np.random.exponential(0.3, N))
y5 = (inc_risk >= np.quantile(inc_risk, 0.80)).astype(int)

feats5 = ["hour", "day_of_week", "temp", "is_ramadan", "is_eid", "crowd_density",
          "outdoor_event", "is_night", "prev_incident", "expat_dense",
          "patrol_density", "cctv_coverage", "heat_stress", "economic_stress", "road_rage"]
X5 = np.column_stack([hr5, dw5, temp5, is_ram5, is_eid5, crowd_density, outdoor_event,
                       night_flag, prev_incident, expat_dense_area, patrol_density,
                       cctv_coverage, heat_stress, economic_stress, road_rage_idx])
X5tr, X5te, y5tr, y5te = train_test_split(X5, y5, test_size=0.2, random_state=42)
m5, m5n, m5cv, m5a = automl_clf(X5tr, y5tr, "Safety Incident")
y5p = m5.predict(X5te)
results["safety_incident"] = {"type": "classification", "task": "Public Safety Incident Prediction",
    "best_algo": m5n, "cv_acc": m5cv, "test_acc": round(float(accuracy_score(y5te, y5p)), 4),
    "all_scores": m5a, "features": feats5, "feature_importance": feat_imp(m5, feats5),
    "gcc_note": "Heat stress & Eid gatherings as Kuwait-specific public safety predictors"}
models["safety_incident"] = m5

# 6. Air Quality Index
print("\n[6/10] Air Quality Index Forecasting")
temp6 = np.random.choice([22, 28, 35, 40, 44, 46], N)
humidity6 = np.random.uniform(20, 80, N)
wind_speed = np.random.exponential(4, N).clip(0, 20)
sand_aod = np.random.beta(2, 5, N)
sandstorm6 = np.random.binomial(1, 0.05, N)
traffic_vol6 = np.random.normal(1000, 300, N).clip(100, 3000)
industry_em = np.random.beta(3, 4, N)
oil_flaring = np.random.beta(2, 6, N)
hour6 = np.random.randint(0, 24, N)
month6 = np.random.randint(1, 13, N)
inversion = np.random.binomial(1, 0.12, N)
desalin_em = np.random.beta(2, 5, N)
construction_dust = np.random.beta(3, 5, N)
humidity_inversion = (humidity6 > 70).astype(int)

aqi = (sandstorm6 * 180 + sand_aod * 120 + traffic_vol6 / 10 + industry_em * 80
       + oil_flaring * 60 + construction_dust * 40 + inversion * 50
       - wind_speed * 5 + temp6 * 0.5 + np.random.normal(80, 20, N)).clip(20, 500)

feats6 = ["temp", "humidity", "wind_speed", "sand_aod", "sandstorm", "traffic_vol",
          "industry_emissions", "oil_flaring", "hour", "month", "inversion",
          "desalination_em", "construction_dust", "humidity_inversion"]
X6 = np.column_stack([temp6, humidity6, wind_speed, sand_aod, sandstorm6, traffic_vol6,
                       industry_em, oil_flaring, hour6, month6, inversion,
                       desalin_em, construction_dust, humidity_inversion])
y6 = aqi
X6tr, X6te, y6tr, y6te = train_test_split(X6, y6, test_size=0.2, random_state=42)
m6, m6n, m6cv, m6a = automl_reg(X6tr, y6tr, "Air Quality")
y6p = m6.predict(X6te)
results["air_quality"] = {"type": "regression", "task": "Air Quality Index Forecasting",
    "best_algo": m6n, "cv_r2": m6cv, "test_r2": round(float(r2_score(y6te, y6p)), 4),
    "test_mae": round(float(mean_absolute_error(y6te, y6p)), 4), "all_scores": m6a,
    "features": feats6, "feature_importance": feat_imp(m6, feats6),
    "gcc_note": "Kuwait sandstorm PM10 can reach 3000μg/m³ — 60x WHO safety limit"}
models["air_quality"] = m6

# 7. Smart Parking Demand
print("\n[7/10] Smart Parking Demand")
hour7 = np.random.randint(6, 23, N)
dow7 = np.random.randint(0, 7, N)
loc_type = np.random.choice([1, 2, 3, 4, 5], N)  # mall, hospital, office, govt, mixed
spaces_total = np.random.randint(50, 2000, N)
temp7 = np.random.choice([22, 28, 35, 40, 44, 46], N)
is_ram7 = np.random.binomial(1, 0.08, N)
is_eid7 = np.random.binomial(1, 0.04, N)
nearby_event = np.random.binomial(1, 0.10, N)
peak7 = ((hour7 > 10) & (hour7 < 22)).astype(int)
ev_charging = np.random.binomial(1, 0.08, N)
app_guidance = np.random.binomial(1, 0.45, N)
weekend = np.random.binomial(1, 0.28, N)
school_near = np.random.binomial(1, 0.30, N)
valet = np.random.binomial(1, 0.20, N)

occupied = (peak7 * spaces_total * 0.6 + (temp7 > 42).astype(int) * spaces_total * 0.15
            + nearby_event * spaces_total * 0.3 + weekend * spaces_total * 0.2
            + is_eid7 * spaces_total * 0.4 - is_ram7 * spaces_total * 0.1
            + school_near * spaces_total * 0.15
            + np.random.normal(spaces_total * 0.3, spaces_total * 0.05, N)).clip(5, spaces_total)

feats7 = ["hour", "day_of_week", "location_type", "total_spaces", "temp", "is_ramadan",
          "is_eid", "nearby_event", "is_peak", "ev_charging", "app_guidance",
          "is_weekend", "school_nearby", "valet_available"]
X7 = np.column_stack([hour7, dow7, loc_type, spaces_total, temp7, is_ram7, is_eid7,
                       nearby_event, peak7, ev_charging, app_guidance, weekend, school_near, valet])
y7 = occupied
X7tr, X7te, y7tr, y7te = train_test_split(X7, y7, test_size=0.2, random_state=42)
m7, m7n, m7cv, m7a = automl_reg(X7tr, y7tr, "Smart Parking")
y7p = m7.predict(X7te)
results["smart_parking"] = {"type": "regression", "task": "Smart Parking Demand Prediction",
    "best_algo": m7n, "cv_r2": m7cv, "test_r2": round(float(r2_score(y7te, y7p)), 4),
    "test_mae": round(float(mean_absolute_error(y7te, y7p)), 4), "all_scores": m7a,
    "features": feats7, "feature_importance": feat_imp(m7, feats7),
    "gcc_note": "Extreme heat pushes all parking underground — outdoor lots empty in GCC summers"}
models["smart_parking"] = m7

# 8. Infrastructure Maintenance Risk
print("\n[8/10] Infrastructure Maintenance Risk")
infra_type = np.random.choice([1, 2, 3, 4, 5, 6], N)
infra_age = np.random.exponential(15, N).clip(0, 50)
condition = np.random.choice([1, 2, 3, 4, 5], N)
last_maint_days = np.random.exponential(365, N).clip(0, 3650)
traffic_load = np.random.choice([1, 2, 3, 4, 5], N)
salt_exposure = np.random.beta(4, 3, N)
uv_exposure = np.random.beta(6, 2, N)
sand_abrasion = np.random.beta(3, 4, N)
heat_cycles = np.random.normal(50, 5, N).clip(30, 60)
budget_adequacy = np.random.beta(4, 3, N)
prev_failures = np.random.poisson(0.8, N).clip(0, 8)
design_standard = np.random.choice([1, 2, 3, 4, 5], N)
contractor_quality = np.random.choice([1, 2, 3, 4, 5], N)
subsidence_risk = np.random.beta(2, 8, N)

maint_risk = ((infra_age > 30).astype(int) * 2 + (condition < 2).astype(int) * 2
              + prev_failures * 0.8 + (last_maint_days > 730).astype(int) * 2
              + salt_exposure * 2 + heat_cycles / 20
              + (budget_adequacy < 0.3).astype(int) * 1.5
              + (design_standard < 2).astype(int) * 1 + np.random.exponential(0.3, N))
y8 = (maint_risk >= np.quantile(maint_risk, 0.75)).astype(int)

feats8 = ["infra_type", "age_years", "condition_score", "days_since_maintenance", "traffic_load",
          "salt_exposure", "uv_exposure", "sand_abrasion", "heat_cycles_yr", "budget_adequacy",
          "prev_failures", "design_standard", "contractor_quality", "subsidence_risk"]
X8 = np.column_stack([infra_type, infra_age, condition, last_maint_days, traffic_load,
                       salt_exposure, uv_exposure, sand_abrasion, heat_cycles, budget_adequacy,
                       prev_failures, design_standard, contractor_quality, subsidence_risk])
X8tr, X8te, y8tr, y8te = train_test_split(X8, y8, test_size=0.2, random_state=42)
m8, m8n, m8cv, m8a = automl_clf(X8tr, y8tr, "Infra Maintenance")
y8p = m8.predict(X8te)
results["infra_maintenance"] = {"type": "classification", "task": "Infrastructure Maintenance Risk",
    "best_algo": m8n, "cv_acc": m8cv, "test_acc": round(float(accuracy_score(y8te, y8p)), 4),
    "all_scores": m8a, "features": feats8, "feature_importance": feat_imp(m8, feats8),
    "gcc_note": "UV radiation & salt spray degrade Kuwait infrastructure 3x faster than temperate climates"}
models["infra_maintenance"] = m8

# 9. Emergency Response Time
print("\n[9/10] Emergency Response Time")
inc_type9 = np.random.choice([1, 2, 3, 4, 5, 6], N)
severity = np.random.choice([1, 2, 3, 4, 5], N)
hr9 = np.random.randint(0, 24, N)
dw9 = np.random.randint(0, 7, N)
dist9 = np.random.exponential(5, N).clip(0.5, 40)
traffic9 = np.random.choice([1, 2, 3, 4, 5], N)
sand9 = np.random.binomial(1, 0.05, N)
is_ram9 = np.random.binomial(1, 0.08, N)
is_eid9 = np.random.binomial(1, 0.04, N)
units_avail = np.random.poisson(5, N).clip(1, 20)
road_quality9 = np.random.choice([1, 2, 3, 4, 5], N)
dispatch_time = np.random.exponential(2, N).clip(0.5, 15)
gated = np.random.binomial(1, 0.35, N)
address_clarity = np.random.beta(5, 3, N)

response_min = (dist9 * 2 + traffic9 * 3 + sand9 * 10 + dispatch_time + gated * 5
                + (address_clarity < 0.5).astype(int) * 8
                + (units_avail < 2).astype(int) * 8 + is_eid9 * 3
                + (road_quality9 < 2).astype(int) * 5 + np.random.normal(0, 2, N)).clip(2, 90)

feats9 = ["incident_type", "severity", "hour", "day_of_week", "distance_km", "traffic_level",
          "sandstorm", "is_ramadan", "is_eid", "units_available", "road_quality",
          "dispatch_time_min", "gated_community", "address_clarity"]
X9 = np.column_stack([inc_type9, severity, hr9, dw9, dist9, traffic9, sand9, is_ram9, is_eid9,
                       units_avail, road_quality9, dispatch_time, gated, address_clarity])
y9 = response_min
X9tr, X9te, y9tr, y9te = train_test_split(X9, y9, test_size=0.2, random_state=42)
m9, m9n, m9cv, m9a = automl_reg(X9tr, y9tr, "Emergency Response")
y9p = m9.predict(X9te)
results["emergency_response"] = {"type": "regression", "task": "Emergency Response Time Prediction",
    "best_algo": m9n, "cv_r2": m9cv, "test_r2": round(float(r2_score(y9te, y9p)), 4),
    "test_mae": round(float(mean_absolute_error(y9te, y9p)), 4), "all_scores": m9a,
    "features": feats9, "feature_importance": feat_imp(m9, feats9),
    "gcc_note": "Gated compounds & missing street addresses add 5-8 min to Kuwait emergency response"}
models["emergency_response"] = m9

# 10. Smart Building Energy
print("\n[10/10] Smart Building Energy Optimization")
btype = np.random.choice([1, 2, 3, 4, 5], N)
floor_area = np.random.lognormal(5.5, 0.8, N).clip(100, 10000)
occupancy = np.random.beta(5, 3, N)
temp10 = np.random.choice([22, 28, 35, 40, 44, 46], N)
solar_rad10 = np.random.uniform(0, 900, N)
shading = np.random.beta(3, 4, N)
ac_cop = np.random.normal(3.5, 0.8, N).clip(1.5, 6)
insulation_grade = np.random.choice([1, 2, 3, 4, 5], N)
smart_controls = np.random.binomial(1, 0.40, N)
has_solar = np.random.binomial(1, 0.15, N)
occupancy_sensors = np.random.binomial(1, 0.45, N)
bms_installed = np.random.binomial(1, 0.35, N)
glazing_ratio = np.random.beta(3, 4, N)
district_cooling = np.random.binomial(1, 0.30, N)

energy_kwh = (floor_area * 0.08 + (temp10 - 22).clip(0) * floor_area * 0.005
              + occupancy * floor_area * 0.02 - has_solar * floor_area * 0.015
              - smart_controls * floor_area * 0.01 - district_cooling * floor_area * 0.012
              - (insulation_grade - 1) * floor_area * 0.005 + glazing_ratio * floor_area * 0.015
              + np.random.normal(0, floor_area * 0.005, N)).clip(floor_area * 0.02, floor_area * 0.25)

feats10 = ["building_type", "floor_area_sqm", "occupancy_rate", "outdoor_temp_c", "solar_radiation",
           "shading_coefficient", "ac_cop", "insulation_grade", "smart_controls", "has_solar_panels",
           "occupancy_sensors", "bms_installed", "glazing_ratio", "district_cooling"]
X10 = np.column_stack([btype, floor_area, occupancy, temp10, solar_rad10, shading, ac_cop,
                        insulation_grade, smart_controls, has_solar, occupancy_sensors,
                        bms_installed, glazing_ratio, district_cooling])
y10 = energy_kwh
X10tr, X10te, y10tr, y10te = train_test_split(X10, y10, test_size=0.2, random_state=42)
m10, m10n, m10cv, m10a = automl_reg(X10tr, y10tr, "Smart Building")
y10p = m10.predict(X10te)
results["smart_building"] = {"type": "regression", "task": "Smart Building Energy Optimization",
    "best_algo": m10n, "cv_r2": m10cv, "test_r2": round(float(r2_score(y10te, y10p)), 4),
    "test_mae": round(float(mean_absolute_error(y10te, y10p)), 4), "all_scores": m10a,
    "features": feats10, "feature_importance": feat_imp(m10, feats10),
    "gcc_note": "Kuwait buildings use 400kWh/m²/yr — 4x global average — BMS critical for Vision 2035"}
models["smart_building"] = m10

# ── Dashboard ─────────────────────────────────────────────────────
print("\nBuilding dashboard...")
plt.style.use("dark_background")
fig = plt.figure(figsize=(24, 32), facecolor=DARK)
fig.suptitle("GCC Smart City & Infrastructure AI — 10 Model Mega Batch\nAgenThink | Kuwait City",
             fontsize=22, fontweight="bold", color=GOLD, y=0.99)
gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.58, wspace=0.38, top=0.96, bottom=0.03, left=0.06, right=0.97)

score_vals = [r.get("test_r2", r.get("test_acc", 0)) for r in results.values()]
score_types = ["R²" if r["type"] == "regression" else "Acc" for r in results.values()]
pal = [TEAL, GOLD, BLUE, GREEN, RED, ORANGE, PURPLE, CYAN, RED, GREEN]
short = ["Traffic\nFlow", "Grid\nLoad", "Water\nLeak", "Waste\nCollect", "Safety\nIncident",
         "Air\nQuality", "Smart\nParking", "Infra\nMaint", "Emergency\nResponse", "Smart\nBuilding"]

ax0 = fig.add_subplot(gs[0, :]); ax0.set_facecolor("#111827")
bars = ax0.bar(range(10), score_vals, color=pal, alpha=0.85, edgecolor=DARK, linewidth=1.5)
for bar, sv, st in zip(bars, score_vals, score_types):
    ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{st}:{sv:.3f}",
             ha="center", va="bottom", fontsize=8.5, color=WHITE, fontweight="bold")
ax0.set_xticks(range(10)); ax0.set_xticklabels(short, fontsize=9, color=WHITE)
ax0.set_ylim(0, 1.18); ax0.axhline(0.8, color=GREEN, linestyle="--", alpha=0.5)
ax0.set_title("AutoML Performance — All 10 GCC Smart City & Infrastructure Models", color=GOLD, fontsize=13, pad=10)
ax0.tick_params(colors=WHITE); ax0.spines[["top", "right"]].set_visible(False)

# Row 1: Traffic scatter, Grid line, AQI scatter, Parking bar
ax1 = fig.add_subplot(gs[1, 0]); ax1.set_facecolor("#111827")
ax1.scatter(hour[:2000], traffic_volume[:2000], alpha=0.3, s=8, color=TEAL)
ax1.set_xlabel("Hour of Day", color=WHITE, fontsize=8); ax1.set_ylabel("Vehicles/hr", color=WHITE, fontsize=8)
ax1.set_title(f"Traffic Flow by Hour\nR²={results['traffic_flow']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax1.tick_params(colors=WHITE, labelsize=7); ax1.spines[["top", "right"]].set_visible(False)

ax2 = fig.add_subplot(gs[1, 1]); ax2.set_facecolor("#111827")
gl_by_hour = pd.Series(grid_load).groupby(hour2).mean()
ax2.plot(gl_by_hour.index, gl_by_hour.values, color=GOLD, linewidth=2)
ax2.fill_between(gl_by_hour.index, gl_by_hour.values, alpha=0.3, color=GOLD)
ax2.set_xlabel("Hour", color=WHITE, fontsize=8); ax2.set_ylabel("MW", color=WHITE, fontsize=8)
ax2.set_title(f"Grid Load Profile\nR²={results['grid_load']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax2.tick_params(colors=WHITE, labelsize=7); ax2.spines[["top", "right"]].set_visible(False)

ax3 = fig.add_subplot(gs[1, 2]); ax3.set_facecolor("#111827")
ax3.scatter(sand_aod[:2000], aqi[:2000], alpha=0.3, s=8, color=ORANGE)
ax3.set_xlabel("Sand Dust AOD", color=WHITE, fontsize=8); ax3.set_ylabel("AQI", color=WHITE, fontsize=8)
ax3.set_title(f"AQI vs Sand Dust\nR²={results['air_quality']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax3.tick_params(colors=WHITE, labelsize=7); ax3.spines[["top", "right"]].set_visible(False)

ax4 = fig.add_subplot(gs[1, 3]); ax4.set_facecolor("#111827")
pk_by_hour = pd.Series(occupied).groupby(hour7).mean()
ax4.bar(pk_by_hour.index, pk_by_hour.values, color=PURPLE, edgecolor=DARK, alpha=0.85)
ax4.set_xlabel("Hour", color=WHITE, fontsize=8); ax4.set_ylabel("Occupied Spaces", color=WHITE, fontsize=8)
ax4.set_title(f"Parking Demand by Hour\nR²={results['smart_parking']['test_r2']:.3f}", color=GOLD, fontsize=10)
ax4.tick_params(colors=WHITE, labelsize=7); ax4.spines[["top", "right"]].set_visible(False)

# Row 2: Feature importance panels
for col, (rkey, color) in enumerate(zip(
    ["water_leak", "safety_incident", "infra_maintenance", "emergency_response"],
    [BLUE, RED, CYAN, GREEN])):
    ax = fig.add_subplot(gs[2, col]); ax.set_facecolor("#111827")
    fi_d = dict(sorted(results[rkey]["feature_importance"].items(), key=lambda x: x[1])[-7:])
    s = results[rkey].get("test_r2", results[rkey].get("test_acc", 0))
    mt = "R²" if results[rkey]["type"] == "regression" else "Acc"
    ax.barh(list(fi_d.keys()), list(fi_d.values()), color=color, edgecolor=DARK)
    ax.set_title(f"{results[rkey]['task'][:24]}\n{mt}={s:.3f}", color=GOLD, fontsize=9)
    ax.tick_params(colors=WHITE, labelsize=7); ax.spines[["top", "right"]].set_visible(False)

# Row 3: Waste dist + Smart Building scatter
ax9 = fig.add_subplot(gs[3, :2]); ax9.set_facecolor("#111827")
ax9.hist(waste_kg, bins=40, color=GREEN, alpha=0.75, edgecolor=DARK)
ax9.axvline(waste_kg.mean(), color=GOLD, linestyle="--", linewidth=2, label=f"Mean={waste_kg.mean():.0f}kg")
ax9.set_xlabel("Waste (kg)", color=WHITE, fontsize=9); ax9.legend(fontsize=8, facecolor=DARK, labelcolor=WHITE)
ax9.set_title(f"Waste Collection Distribution\nR²={results['waste_collection']['test_r2']:.3f}", color=GOLD, fontsize=11)
ax9.tick_params(colors=WHITE, labelsize=8); ax9.spines[["top", "right"]].set_visible(False)

ax10 = fig.add_subplot(gs[3, 2:]); ax10.set_facecolor("#111827")
ax10.scatter(floor_area[:2000], energy_kwh[:2000], c=temp10[:2000], cmap="YlOrRd", s=10, alpha=0.5)
ax10.set_xlabel("Floor Area (m²)", color=WHITE, fontsize=9); ax10.set_ylabel("Energy kWh/yr", color=WHITE, fontsize=9)
ax10.set_title(f"Building Energy vs Area\nR²={results['smart_building']['test_r2']:.3f}", color=GOLD, fontsize=11)
ax10.tick_params(colors=WHITE, labelsize=8); ax10.spines[["top", "right"]].set_visible(False)

# Row 4: Algorithm heatmap + summary
ax11 = fig.add_subplot(gs[4, :3]); ax11.set_facecolor("#111827")
matrix = []
for key in results:
    r = results[key]
    row = [r["all_scores"].get("RandomForest", 0), r["all_scores"].get("GradientBoosting", 0),
           r["all_scores"].get("ExtraTrees", 0),
           r["all_scores"].get("LogisticRegression", r["all_scores"].get("Ridge", 0)),
           r["all_scores"].get("DecisionTree", 0)]
    matrix.append([max(0.0, float(v)) for v in row])
matrix = np.array(matrix)
im11 = ax11.imshow(matrix, cmap="YlGn", aspect="auto", vmin=0.3, vmax=1.0)
for i in range(10):
    for j in range(5):
        ax11.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8,
                  color="black" if matrix[i, j] > 0.65 else WHITE)
ax11.set_xticks(range(5)); ax11.set_xticklabels(["RF", "GB", "ET", "LR", "DT"], color=WHITE, fontsize=9)
ax11.set_yticks(range(10)); ax11.set_yticklabels(short, color=WHITE, fontsize=8)
ax11.set_title("AutoML Algorithm Competition", color=GOLD, fontsize=12)
plt.colorbar(im11, ax=ax11, fraction=0.03)

ax12 = fig.add_subplot(gs[4, 3]); ax12.set_facecolor("#111827"); ax12.axis("off")
lines = [("GCC SMART CITY AI", GOLD, 12, True), ("10 Models Trained", WHITE, 10, True), ("", WHITE, 8, False), ("Scores:", WHITE, 9, True)]
for key, r in results.items():
    s = r.get("test_r2", r.get("test_acc", 0)); m = "R²" if r["type"] == "regression" else "Ac"
    c = GREEN if s >= 0.8 else ORANGE if s >= 0.5 else RED
    lines.append((f"{m}={s:.3f} {r['task'][:22]}", c, 7.5, False))
y_pos = 0.97
for txt, col, sz, bold in lines:
    ax12.text(0.03, y_pos, txt, transform=ax12.transAxes, fontsize=sz, color=col,
              fontweight="bold" if bold else "normal", va="top"); y_pos -= 0.065

plt.savefig(f"{OUT}/gcc_smartcity_ai_dashboard.png", dpi=150, bbox_inches="tight", facecolor=DARK, edgecolor="none")
plt.close(); print("  ✓ Dashboard saved")

print("\nSaving models...")
for name, model in models.items(): joblib.dump(model, f"{OUT}/model_{name}.pkl")
with open(f"{OUT}/automl_results.json", "w") as f: json.dump(results, f, indent=2)
readme = "# GCC Smart City & Infrastructure AI\n**AgenThink | Kuwait City**\n\n| # | Model | Type | Score |\n|---|-------|------|-------|\n"
for i, (key, r) in enumerate(results.items(), 1):
    s = r.get("test_r2", r.get("test_acc", 0)); m = "R²" if r["type"] == "regression" else "Accuracy"
    readme += f"| {i} | {r['task']} | {r['type'].title()} | {m}: {s:.3f} |\n"
readme += "\n## License\nMIT\n"
with open(f"{OUT}/README.md", "w") as f: f.write(readme)

print("\n" + "="*65 + "\n  SMART CITY AI — FINAL REPORT\n" + "="*65)
for key, r in results.items():
    s = r.get("test_r2", r.get("test_acc", 0)); m = "R²  " if r["type"] == "regression" else "Acc "
    flag = "✅" if s >= 0.75 else "⚠️ " if s >= 0.50 else "📈"
    print(f"  {r['task']:<38} {r['best_algo']:<20} {m} {s:.4f}  {flag}")
total = sum(1 for r in results.values() if r.get("test_r2", r.get("test_acc", 0)) >= 0.75)
print(f"\n  {total}/10 models ≥75%  |  ✅ Ready for GitHub\n" + "="*65)
