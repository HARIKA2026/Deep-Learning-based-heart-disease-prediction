from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    jsonify,
    send_file,
)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import os
import pickle
import tempfile
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

app = Flask(__name__)

# ==============================
# App Configuration
# ==============================
app.config["SECRET_KEY"] = "your_secret_key_here"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ==============================
# Paths
# ==============================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "heart_disease_13_features_improved.keras")
SCALER_PATH = os.path.join(BASE_DIR, "heart_scaler.pkl")
RULES_PATH = os.path.join(BASE_DIR, "association_rules.csv")

# ==============================
# Global Objects
# ==============================
model = None
scaler = None
rules_df = None

# ==============================
# Load Model
# ==============================
try:
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print("✅ Model loaded successfully.")
    else:
        print("⚠ Model file not found.")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# ==============================
# Load Scaler
# ==============================
try:
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "rb") as f:
            scaler_data = pickle.load(f)
            scaler = scaler_data["scaler"] if isinstance(scaler_data, dict) else scaler_data
        print("✅ Scaler loaded successfully.")
    else:
        print("⚠ Scaler file not found.")
except Exception as e:
    print(f"❌ Error loading scaler: {e}")

# ==============================
# Load Association Rules
# ==============================
try:
    if os.path.exists(RULES_PATH):
        rules_df = pd.read_csv(RULES_PATH)
        print("✅ Association rules loaded successfully.")
    else:
        print("⚠ Association rules file not found.")
except Exception as e:
    print(f"❌ Error loading association rules: {e}")

# ==============================
# Database Models
# ==============================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)


class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    account_record_id = db.Column(db.Integer, nullable=False)

    age = db.Column(db.Float, nullable=False)
    sex = db.Column(db.Float, nullable=False)
    cp = db.Column(db.Float, nullable=False)
    bp = db.Column(db.Float, nullable=False)
    chol = db.Column(db.Float, nullable=False)
    fbs = db.Column(db.Float, nullable=False)
    ecg = db.Column(db.Float, nullable=False)
    hr = db.Column(db.Float, nullable=False)
    angina = db.Column(db.Float, nullable=False)
    oldpeak = db.Column(db.Float, nullable=False)
    slope = db.Column(db.Float, nullable=False)
    ca = db.Column(db.Float, nullable=False)
    thal = db.Column(db.Float, nullable=False)

    disease = db.Column(db.String(20), nullable=False)
    probability = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(30), nullable=False)
    created_at = db.Column(db.DateTime, server_default=db.func.now())

    __table_args__ = (
        db.UniqueConstraint("user_id", "account_record_id", name="unique_user_record_id"),
    )


# ==============================
# Auth Routes
# ==============================
@app.route("/")
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        full_name = request.form["full_name"].strip()
        email = request.form["email"].strip().lower()
        username = request.form["username"].strip()
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("signup"))

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return redirect(url_for("signup"))

        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
            return redirect(url_for("signup"))

        if User.query.filter_by(username=username).first():
            flash("Username already taken.", "danger")
            return redirect(url_for("signup"))

        new_user = User(
            full_name=full_name,
            email=email,
            username=username,
            password_hash=generate_password_hash(password),
        )

        db.session.add(new_user)
        db.session.commit()

        flash("Account created successfully.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["POST"])
def login_post():
    username = request.form["username"].strip()
    password = request.form["password"]

    user = User.query.filter_by(username=username).first()

    if user and check_password_hash(user.password_hash, password):
        session["user_id"] = user.id
        session["username"] = user.username
        return redirect(url_for("dashboard"))

    flash("Invalid username or password.", "danger")
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        flash("Please log in first.", "danger")
        return redirect(url_for("login"))

    history = (
        PredictionHistory.query.filter_by(user_id=session["user_id"])
        .order_by(PredictionHistory.account_record_id.asc())
        .all()
    )

    return render_template(
        "dashboard.html",
        username=session.get("username"),
        history=history
    )

def humanize_rule_text(text):
    if not text:
        return ""

    replacements = {
        "HeartDisease_Presence": "Heart Disease Presence",
        "HeartDisease_Absence": "Heart Disease Absence",

        "Sex_1": "Male",
        "Sex_0": "Female",

        "Chest_pain_type_1": "Typical Angina",
        "Chest_pain_type_2": "Atypical Angina",
        "Chest_pain_type_3": "Non-anginal Pain",
        "Chest_pain_type_4": "Asymptomatic Chest Pain",

        "FBS_over_120_1": "Fasting Blood Sugar > 120",
        "FBS_over_120_0": "Fasting Blood Sugar ≤ 120",

        "EKG_results_0": "Normal ECG",
        "EKG_results_1": "ST-T Abnormality",
        "EKG_results_2": "Left Ventricular Hypertrophy",

        "Exercise_angina_1": "Exercise Angina Present",
        "Exercise_angina_0": "No Exercise Angina",

        "Slope_of_ST_1": "Upsloping ST",
        "Slope_of_ST_2": "Flat ST",
        "Slope_of_ST_3": "Downsloping ST",

        "Number_of_vessels_fluro_0": "0 Major Vessels",
        "Number_of_vessels_fluro_1": "1 Major Vessel",
        "Number_of_vessels_fluro_2": "2 Major Vessels",
        "Number_of_vessels_fluro_3": "3 Major Vessels",

        "Thallium_3": "Normal Thallium",
        "Thallium_6": "Fixed Defect",
        "Thallium_7": "Reversible Defect",

        "Age_Age_Low": "Lower Age Group",
        "Age_Age_Medium": "Middle Age Group",
        "Age_Age_High": "Higher Age Group",

        "BP_BP_Low": "Low Blood Pressure",
        "BP_BP_Medium": "Medium Blood Pressure",
        "BP_BP_High": "High Blood Pressure",

        "Cholesterol_Cholesterol_Low": "Low Cholesterol",
        "Cholesterol_Cholesterol_Medium": "Medium Cholesterol",
        "Cholesterol_Cholesterol_High": "High Cholesterol",

        "Max_HR_Max_HR_Low": "Low Maximum Heart Rate",
        "Max_HR_Max_HR_Medium": "Medium Maximum Heart Rate",
        "Max_HR_Max_HR_High": "High Maximum Heart Rate",

        "ST_depression_ST_depression_Low": "Low ST Depression",
        "ST_depression_ST_depression_Medium": "Medium ST Depression",
        "ST_depression_ST_depression_High": "High ST Depression",
    }

    parts = [part.strip() for part in str(text).split(",")]
    readable_parts = []

    for part in parts:
        readable_parts.append(replacements.get(part, part.replace("_", " ")))

    return ", ".join(readable_parts)

@app.route("/all_risk_patterns")
def all_risk_patterns():
    if "user_id" not in session:
        flash("Please log in first.", "danger")
        return redirect(url_for("login"))

    patterns = []

    if rules_df is not None and not rules_df.empty:
        filtered_rules = rules_df[
            rules_df["consequents"].astype(str).str.contains("HeartDisease_Presence", na=False)
        ].copy()

        patterns = filtered_rules.to_dict(orient="records")

        # 🔥 IMPORTANT FIX (this was missing or wrong)
        for rule in patterns:
            rule["antecedents_readable"] = humanize_rule_text(rule.get("antecedents", ""))
            rule["consequents_readable"] = humanize_rule_text(rule.get("consequents", ""))

    return render_template(
        "all_risk_patterns.html",
        username=session.get("username"),
        patterns=patterns
    )

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


# ==============================
# ML Helper Functions
# ==============================
def preprocess_input(features):
    patient = np.array(features, dtype=float).reshape(1, 13)
    scaled = scaler.transform(patient) if scaler is not None else patient
    return patient, scaled

def patient_items_from_input(features):
    """
    Convert patient input into rule-style items so we can match
    the patient against association-analysis antecedents.
    """
    age = float(features[0])
    sex = int(features[1])
    cp = int(features[2])
    bp = float(features[3])
    chol = float(features[4])
    fbs = int(features[5])
    ecg = int(features[6])
    hr = float(features[7])
    oldpeak = float(features[9])
    slope = int(features[10])
    ca = int(features[11])
    thal = int(features[12])

    def low_med_high(name, value, low_thr, high_thr):
        if value <= low_thr:
            return f"{name}_{name}_Low"
        elif value <= high_thr:
            return f"{name}_{name}_Medium"
        return f"{name}_{name}_High"

    items = set()

    # Numeric columns were binned in association_analysis.py into Low/Medium/High
    items.add(low_med_high("Age", age, 45, 60))
    items.add(low_med_high("BP", bp, 120, 140))
    items.add(low_med_high("Cholesterol", chol, 200, 240))
    items.add(low_med_high("Max_HR", hr, 100, 150))
    items.add(low_med_high("ST_depression", oldpeak, 1.0, 2.0))

    # Categorical columns were stored as exact values in rules
    items.add(f"Sex_{sex}")
    items.add(f"Chest_pain_type_{cp}")
    items.add(f"FBS_over_120_{fbs}")
    items.add(f"EKG_results_{ecg}")
    items.add(f"Slope_of_ST_{slope}")
    items.add(f"Number_of_vessels_fluro_{ca}")
    items.add(f"Thallium_{thal}")

    return items

def readable_risk_factor(item):
    """
    Convert rule item text into user-friendly risk-factor text.
    """
    mapping = {
        "Sex_1": "Male",
        "Sex_0": "Female",
        "Chest_pain_type_1": "Typical Angina",
        "Chest_pain_type_2": "Atypical Angina",
        "Chest_pain_type_3": "Non-anginal Pain",
        "Chest_pain_type_4": "Asymptomatic Chest Pain",
        "FBS_over_120_1": "High Fasting Blood Sugar",
        "FBS_over_120_0": "Normal Fasting Blood Sugar",
        "EKG_results_0": "Normal ECG",
        "EKG_results_1": "ST-T Abnormality",
        "EKG_results_2": "Left Ventricular Hypertrophy",
        "Slope_of_ST_1": "Upsloping ST",
        "Slope_of_ST_2": "Flat ST",
        "Slope_of_ST_3": "Downsloping ST",
        "Number_of_vessels_fluro_0": "No Major Vessel Fluoroscopy Finding",
        "Number_of_vessels_fluro_1": "1 Major Vessel Involved",
        "Number_of_vessels_fluro_2": "2 Major Vessels Involved",
        "Number_of_vessels_fluro_3": "3 Major Vessels Involved",
        "Thallium_3": "Normal Thallium Test",
        "Thallium_6": "Fixed Defect",
        "Thallium_7": "Reversible Defect",
        "Age_Age_Low": "Lower Age Group",
        "Age_Age_Medium": "Middle Age Group",
        "Age_Age_High": "Higher Age Group",
        "BP_BP_Low": "Lower Blood Pressure Range",
        "BP_BP_Medium": "Medium Blood Pressure Range",
        "BP_BP_High": "High Blood Pressure Range",
        "Cholesterol_Cholesterol_Low": "Lower Cholesterol Range",
        "Cholesterol_Cholesterol_Medium": "Medium Cholesterol Range",
        "Cholesterol_Cholesterol_High": "High Cholesterol Range",
        "Max_HR_Max_HR_Low": "Low Maximum Heart Rate",
        "Max_HR_Max_HR_Medium": "Medium Maximum Heart Rate",
        "Max_HR_Max_HR_High": "High Maximum Heart Rate",
        "ST_depression_ST_depression_Low": "Low ST Depression",
        "ST_depression_ST_depression_Medium": "Medium ST Depression",
        "ST_depression_ST_depression_High": "High ST Depression",
    }

    return mapping.get(item, item.replace("_", " "))


def get_association_risk_factors(features, limit=6):
    """
    Determine risk factors from association-analysis rules by
    matching patient items against HeartDisease_Presence antecedents.
    """
    if rules_df is None or rules_df.empty:
        return []

    patient_items = patient_items_from_input(features)

    presence_rules = rules_df[
        rules_df["consequents"].astype(str).str.contains("HeartDisease_Presence", na=False)
    ].copy()

    matched = []

    for _, row in presence_rules.iterrows():
        antecedent_text = str(row["antecedents"])
        antecedent_items = [item.strip() for item in antecedent_text.split(",")]

        matched_items = [item for item in antecedent_items if item in patient_items]

        if matched_items:
            matched.append({
                "items": matched_items,
                "confidence": float(row.get("confidence", 0)),
                "lift": float(row.get("lift", 0))
            })

    matched.sort(key=lambda x: (x["confidence"], x["lift"]), reverse=True)

    final_factors = []
    seen = set()

    for entry in matched:
        for item in entry["items"]:
            label = readable_risk_factor(item)
            if label not in seen:
                seen.add(label)
                final_factors.append(label)
            if len(final_factors) >= limit:
                return final_factors

    return final_factors


def cnn_predict(scaled):
    if model is None:
        return None, 0.0

    split_inputs = [scaled[:, i].reshape(-1, 1, 1) for i in range(13)]
    prediction = model.predict(split_inputs, verbose=0)
    prob = float(prediction[0][0])
    label = 1 if prob >= 0.5 else 0
    return label, prob



def probability_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.7:
        return "Moderate Risk"
    return "High Risk"


def get_top_rules(limit=5, disease_label="Yes"):
    if rules_df is None or rules_df.empty:
        return []

    filtered_rules = rules_df.copy()

    if disease_label == "Yes":
        filtered_rules = filtered_rules[
            filtered_rules["consequents"].astype(str).str.contains("HeartDisease_Presence", na=False)
        ]
    else:
        return []

    top_rules = filtered_rules.head(limit).copy()
    return top_rules.to_dict(orient="records")


# ==============================
# Prediction API
# ==============================
@app.route("/predict", methods=["POST"])
def predict():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON data."}), 400

    features = data.get("features", [])

    if len(features) != 13:
        return jsonify({"error": "Exactly 13 features are required."}), 400

    try:
        features = [float(x) for x in features]
    except ValueError:
        return jsonify({"error": "All features must be numeric."}), 400

    patient, scaled = preprocess_input(features)

    if model is not None:
        label, prob = cnn_predict(scaled)
        disease = "Yes" if label == 1 else "No"
    else:
        disease = "Model Not Loaded"
        prob = 0.0

    risk_level = probability_level(prob)

    if disease == "Yes":
        risks = get_association_risk_factors(features, limit=6)
        rules = get_top_rules(limit=5, disease_label="Yes")
    else:
        risks = []
        rules = []
    last_user_record = (
    PredictionHistory.query.filter_by(user_id=session["user_id"])
    .order_by(PredictionHistory.account_record_id.desc())
    .first())

    next_account_record_id = 1 if last_user_record is None else last_user_record.account_record_id + 1
    history_row = PredictionHistory(
        user_id=session["user_id"],
        account_record_id=next_account_record_id,
        age=float(features[0]),
        sex=float(features[1]),
        cp=float(features[2]),
        bp=float(features[3]),
        chol=float(features[4]),
        fbs=float(features[5]),
        ecg=float(features[6]),
        hr=float(features[7]),
        angina=float(features[8]),
        oldpeak=float(features[9]),
        slope=float(features[10]),
        ca=float(features[11]),
        thal=float(features[12]),
        disease=disease,
        probability=float(prob),
        risk_level=risk_level,)
    db.session.add(history_row)
    db.session.commit()

    return jsonify({
        "disease": disease,
        "probability": round(prob, 4),
        "risk_level": risk_level,
        "risk_factors": risks,
        "rules": rules
    })

#================================================
# history_data
#================================================

@app.route("/history_data", methods=["GET"])
def history_data():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    history = (
        PredictionHistory.query.filter_by(user_id=session["user_id"])
        .order_by(PredictionHistory.account_record_id.asc())
        .all()
    )

    records = []
    for row in history:
        records.append({
            "account_record_id": row.account_record_id,
            "age": row.age,
            "sex": row.sex,
            "cp": row.cp,
            "bp": row.bp,
            "chol": row.chol,
            "fbs": row.fbs,
            "ecg": row.ecg,
            "hr": row.hr,
            "angina": row.angina,
            "oldpeak": row.oldpeak,
            "slope": row.slope,
            "ca": row.ca,
            "thal": row.thal,
            "disease": row.disease,
            "risk_level": row.risk_level,
            "probability": row.probability,
            "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S") if row.created_at else ""
        })

    return jsonify({"history": records})
# ==============================
# PDF Report Download
# ==============================
@app.route("/download_report", methods=["POST"])
def download_report():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid report data."}), 400

    username = session.get("username", "user")
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    temp_dir = tempfile.gettempdir()
    report_filename = f"heart_report_{username}_{timestamp}.pdf"
    report_path = os.path.join(temp_dir, report_filename)

    doc = SimpleDocTemplate(report_path, pagesize=A4)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("Heart Disease Prediction Report", styles["Title"]))
    content.append(Spacer(1, 12))

    content.append(Paragraph(f"Username: {username}", styles["Normal"]))
    content.append(Paragraph(f"Disease: {data.get('disease', 'N/A')}", styles["Normal"]))
    content.append(Paragraph(f"Probability: {data.get('probability', 'N/A')}", styles["Normal"]))
    content.append(Paragraph(f"Risk Level: {data.get('risk_level', 'N/A')}", styles["Normal"]))
    content.append(Spacer(1, 12))

    content.append(Paragraph("Risk Factors:", styles["Heading3"]))
    for risk in data.get("risk_factors", []):
        content.append(Paragraph(f"- {risk}", styles["Normal"]))

    rules = data.get("rules", [])
    if rules:
        content.append(Spacer(1, 12))
        content.append(Paragraph("Top Association Rules:", styles["Heading3"]))
        for rule in rules:
            support = float(rule.get("support", 0))
            confidence = float(rule.get("confidence", 0))
            lift = float(rule.get("lift", 0))

            rule_text = (
                f"{rule.get('antecedents', '')} → {rule.get('consequents', '')} "
                f"(Support: {support:.3f}, Confidence: {confidence:.3f}, Lift: {lift:.3f})"
            )
            content.append(Paragraph(rule_text, styles["Normal"]))

    doc.build(content)

    return send_file(report_path, as_attachment=True, download_name=report_filename)


# ==============================
# Run App
# ==============================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    #app.run(debug=True)
    app.run(debug=True, use_reloader=False)