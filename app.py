import os
import json
import joblib
import numpy as np
import pandas as pd

from flask import Flask, render_template, request, send_file, redirect
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

from agents.investigation_agent import FraudInvestigationAgent
from agents.alert_manager import FraudAlertManager


# =====================================
# FLASK CONFIGURATION
# =====================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(REPORT_DIR, "latest_predictions.csv")
INVESTIGATION_PATH = os.path.join(REPORT_DIR, "investigation_report.csv")
HISTORY_PATH = os.path.join(REPORT_DIR, "investigation_history.csv")
ALERT_PATH = os.path.join(REPORT_DIR, "latest_alerts.csv")
ALERT_HISTORY_PATH = os.path.join(REPORT_DIR, "alert_history.csv")

ALLOWED_EXTENSIONS = {"csv"}

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# =====================================
# MODEL PATHS
# =====================================

RANDOM_FOREST_PATH = os.path.join(
    MODEL_DIR, "random_forest_optimized.pkl"
)

ANN_MODEL_PATH = os.path.join(
    MODEL_DIR, "ann_fraud_model.keras"
)

SCALER_PATH = os.path.join(
    MODEL_DIR, "day5_scaler.pkl"
)

FEATURES_PATH = os.path.join(
    MODEL_DIR, "day5_feature_names.pkl"
)

RF_THRESHOLD_PATH = os.path.join(
    MODEL_DIR, "fraud_threshold.json"
)

ANN_THRESHOLD_PATH = os.path.join(
    MODEL_DIR, "ann_threshold.json"
)


# =====================================
# LOAD TRAINED MODELS
# =====================================

print("Loading trained models...")

random_forest_model = joblib.load(RANDOM_FOREST_PATH)
ann_model = load_model(ANN_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

feature_names = list(joblib.load(FEATURES_PATH))

print("Models loaded successfully!")


# =====================================
# LOAD MODEL THRESHOLDS
# =====================================

def read_threshold(file_path):

    with open(file_path, "r") as file:
        threshold_data = json.load(file)

    def find_threshold(value):

        if isinstance(value, dict):

            for key, item in value.items():

                if "threshold" in key.lower():

                    try:
                        return float(item)
                    except (TypeError, ValueError):
                        pass

            for item in value.values():

                result = find_threshold(item)

                if result is not None:
                    return result

        elif isinstance(value, list):

            for item in value:

                result = find_threshold(item)

                if result is not None:
                    return result

        return None

    threshold = find_threshold(threshold_data)

    if threshold is None:
        raise ValueError(f"No threshold found in {file_path}")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    return threshold


rf_threshold = read_threshold(RF_THRESHOLD_PATH)
ann_threshold = read_threshold(ANN_THRESHOLD_PATH)


# =====================================
# COMMON HELPER FUNCTIONS
# =====================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() == "csv"
    )


def prepare_input_data(dataframe):

    dataframe.columns = (
        dataframe.columns.astype(str).str.strip()
    )

    missing_columns = [
        column for column in feature_names
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    input_data = dataframe[feature_names].copy()

    for column in feature_names:

        input_data[column] = pd.to_numeric(
            input_data[column],
            errors="raise"
        )

    if not np.isfinite(
        input_data.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "CSV contains missing or infinite feature values."
        )

    input_data[["Time", "Amount"]] = scaler.transform(
        input_data[["Time", "Amount"]]
    )

    return input_data


# =====================================
# RISK LEVEL CALCULATION
# =====================================

def calculate_risk_level(probabilities):

    return np.select(
        [
            probabilities < 0.30,
            (probabilities >= 0.30) & (probabilities < 0.70),
            probabilities >= 0.70
        ],
        [
            "LOW",
            "MEDIUM",
            "HIGH"
        ],
        default="LOW"
    )


# =====================================
# INVESTIGATION ANALYTICS
# =====================================

def get_investigation_analytics():

    result = {
        "history_available": False,
        "history_total": 0,
        "history_high": 0,
        "history_medium": 0,
        "history_low": 0,
        "average_risk": 0,
        "high_percentage": 0,
        "medium_percentage": 0,
        "low_percentage": 0,
        "history_records": [],
        "history_error": None
    }

    if not os.path.exists(HISTORY_PATH):
        return result

    try:

        history = pd.read_csv(HISTORY_PATH)

        if history.empty:
            return result

        required = [
            "Investigation_Priority",
            "Risk_Score",
            "Investigation_Time",
            "Transaction_ID"
        ]

        missing = [
            column for column in required
            if column not in history.columns
        ]

        if missing:

            result["history_error"] = (
                "Missing history columns: "
                + ", ".join(missing)
            )

            return result

        history["Risk_Score"] = pd.to_numeric(
            history["Risk_Score"],
            errors="coerce"
        )

        history["Investigation_Priority"] = (
            history["Investigation_Priority"]
            .astype(str)
            .str.upper()
        )

        history = history.dropna(
            subset=["Risk_Score"]
        )

        if history.empty:
            return result

        total = len(history)

        high = int(
            (history["Investigation_Priority"] == "HIGH").sum()
        )

        medium = int(
            (history["Investigation_Priority"] == "MEDIUM").sum()
        )

        low = int(
            (history["Investigation_Priority"] == "LOW").sum()
        )

        recent = history.tail(100).iloc[::-1]

        result.update({

            "history_available": True,
            "history_total": total,
            "history_high": high,
            "history_medium": medium,
            "history_low": low,

            "average_risk": round(
                float(history["Risk_Score"].mean()), 2
            ),

            "high_percentage": round(
                high / total * 100, 1
            ),

            "medium_percentage": round(
                medium / total * 100, 1
            ),

            "low_percentage": round(
                low / total * 100, 1
            ),

            "history_records": recent.to_dict(
                orient="records"
            )

        })

        return result

    except Exception as error:

        result["history_error"] = str(error)

        return result


# =====================================
# ALERT ANALYTICS
# =====================================

def get_alert_analytics():

    result = {

        "alert_history_available": False,
        "alert_total": 0,

        "critical_alerts": 0,
        "warning_alerts": 0,

        "open_alerts": 0,
        "investigating_alerts": 0,
        "resolved_alerts": 0,

        "alert_records": [],
        "alert_error": None

    }

    if not os.path.exists(ALERT_HISTORY_PATH):
        return result

    try:

        alerts = pd.read_csv(ALERT_HISTORY_PATH)

        if alerts.empty:

            result["alert_history_available"] = True

            return result

        required = [
            "Alert_ID",
            "Alert_Time",
            "Transaction_ID",
            "Risk_Score",
            "Alert_Severity",
            "Alert_Status",
            "Alert_Message"
        ]

        missing = [
            column for column in required
            if column not in alerts.columns
        ]

        if missing:

            result["alert_error"] = (
                "Missing alert columns: "
                + ", ".join(missing)
            )

            return result

        alerts["Alert_Severity"] = (
            alerts["Alert_Severity"]
            .astype(str)
            .str.upper()
        )

        alerts["Alert_Status"] = (
            alerts["Alert_Status"]
            .astype(str)
            .str.upper()
        )

        result.update({

            "alert_history_available": True,

            "alert_total": len(alerts),

            "critical_alerts": int(
                (alerts["Alert_Severity"] == "CRITICAL").sum()
            ),

            "warning_alerts": int(
                (alerts["Alert_Severity"] == "WARNING").sum()
            ),

            "open_alerts": int(
                (alerts["Alert_Status"] == "OPEN").sum()
            ),

            "investigating_alerts": int(
                (alerts["Alert_Status"] == "INVESTIGATING").sum()
            ),

            "resolved_alerts": int(
                (alerts["Alert_Status"] == "RESOLVED").sum()
            ),

            "alert_records": alerts.tail(100).iloc[::-1].to_dict(
                orient="records"
            )

        })

        return result

    except Exception as error:

        result["alert_error"] = str(error)

        return result


# =====================================
# SHARED TEMPLATE DATA
# =====================================

def dashboard_context():

    return {

        "rf_threshold": round(rf_threshold, 4),
        "ann_threshold": round(ann_threshold, 4),

        **get_investigation_analytics(),
        **get_alert_analytics()

    }


# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        **dashboard_context()
    )


# =====================================
# PREDICTION ROUTE
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    uploaded_file = request.files.get("file")

    selected_model = request.form.get("model")

    try:

        if uploaded_file is None or uploaded_file.filename == "":
            raise ValueError("Please select a CSV file.")

        if not allowed_file(uploaded_file.filename):
            raise ValueError("Only CSV files are allowed.")

        if selected_model not in ["random_forest", "ann"]:
            raise ValueError("Select a valid detection model.")

        filename = secure_filename(uploaded_file.filename)

        dataframe = pd.read_csv(uploaded_file)

        if dataframe.empty:
            raise ValueError("The uploaded CSV is empty.")

        if len(dataframe) > 100000:
            raise ValueError(
                "Maximum upload size is 100,000 rows."
            )

        input_data = prepare_input_data(dataframe)

        if selected_model == "random_forest":

            probabilities = (
                random_forest_model.predict_proba(input_data)[:, 1]
            )

            threshold = rf_threshold

            model_name = "Random Forest"

        else:

            probabilities = ann_model.predict(
                input_data.to_numpy(dtype=np.float32),
                verbose=0
            ).flatten()

            threshold = ann_threshold

            model_name = "Artificial Neural Network"

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results = dataframe.copy()

        results["Fraud_Probability"] = np.round(
            probabilities, 4
        )

        results["Prediction"] = np.where(
            predictions == 1,
            "FRAUD",
            "LEGITIMATE"
        )

        results["Risk_Level"] = calculate_risk_level(
            probabilities
        )

        results["Model_Used"] = model_name

        results.to_csv(
            OUTPUT_PATH,
            index=False
        )

        return render_template(

            "index.html",

            total_transactions=len(results),

            fraud_count=int(
                (predictions == 1).sum()
            ),

            legitimate_count=int(
                (predictions == 0).sum()
            ),

            model_name=model_name,

            threshold=round(threshold, 4),

            results=results.head(20).to_dict(
                orient="records"
            ),

            download_ready=True,

            **dashboard_context()

        )

    except Exception as error:

        return render_template(
            "index.html",
            error=str(error),
            **dashboard_context()
        )


# =====================================
# INVESTIGATION ROUTE
# =====================================

@app.route("/investigate", methods=["POST"])
def investigate():

    if not os.path.exists(OUTPUT_PATH):

        return render_template(
            "index.html",
            error="Run transaction predictions first.",
            **dashboard_context()
        )

    try:

        agent = FraudInvestigationAgent()

        report = agent.run_investigation()

        return render_template(

            "index.html",

            investigation_done=True,

            investigation_total=len(report),

            high_count=int(
                (report["Investigation_Priority"] == "HIGH").sum()
            ),

            medium_count=int(
                (report["Investigation_Priority"] == "MEDIUM").sum()
            ),

            low_count=int(
                (report["Investigation_Priority"] == "LOW").sum()
            ),

            investigation_results=report.to_dict(
                orient="records"
            ),

            **dashboard_context()

        )

    except Exception as error:

        return render_template(
            "index.html",
            error="Investigation failed: " + str(error),
            **dashboard_context()
        )


# =====================================
# ALERT GENERATION ROUTE
# =====================================

@app.route("/generate-alerts", methods=["POST"])
def generate_alerts():

    if not os.path.exists(INVESTIGATION_PATH):

        return render_template(
            "index.html",
            error=(
                "Run fraud investigation before generating alerts."
            ),
            **dashboard_context()
        )

    try:

        manager = FraudAlertManager()

        investigations = manager.load_investigations()

        alert_report = manager.generate_alerts(
            investigations
        )

        return render_template(

            "index.html",

            alert_generation_done=True,

            generated_alert_count=len(alert_report),

            generated_critical_count=int(
                (
                    alert_report["Alert_Severity"] == "CRITICAL"
                ).sum()
            ) if not alert_report.empty else 0,

            generated_warning_count=int(
                (
                    alert_report["Alert_Severity"] == "WARNING"
                ).sum()
            ) if not alert_report.empty else 0,

            generated_alert_records=alert_report.to_dict(
                orient="records"
            ),

            **dashboard_context()

        )

    except Exception as error:

        return render_template(
            "index.html",
            error="Alert generation failed: " + str(error),
            **dashboard_context()
        )


# =====================================
# INVESTIGATION HISTORY PAGE
# =====================================

@app.route("/history")
def history():

    return render_template(
        "index.html",
        show_history=True,
        **dashboard_context()
    )


# =====================================
# ALERT HISTORY PAGE
# =====================================

@app.route("/alerts")
def alerts():

    return render_template(
        "index.html",
        show_alerts=True,
        **dashboard_context()
    )


# =====================================
# DAY 17: UPDATE ALERT STATUS
# =====================================

@app.route("/update-alert-status", methods=["POST"])
def update_alert_status():

    alert_id = request.form.get(
        "alert_id", ""
    ).strip()

    new_status = request.form.get(
        "new_status", ""
    ).strip().upper()

    # Allowed status transitions
    allowed_transitions = {
        "OPEN": "INVESTIGATING",
        "INVESTIGATING": "RESOLVED"
    }

    if not alert_id:
        return "Missing alert ID.", 400

    if new_status not in {"INVESTIGATING", "RESOLVED"}:
        return "Invalid alert status.", 400

    if not os.path.exists(ALERT_HISTORY_PATH):
        return "Alert history file not found.", 404

    try:

        alerts_df = pd.read_csv(
            ALERT_HISTORY_PATH,
            dtype={"Alert_ID": str}
        )

        if (
            "Alert_ID" not in alerts_df.columns
            or "Alert_Status" not in alerts_df.columns
        ):

            return (
                "Alert history is missing required columns.",
                400
            )

        matching = (
            alerts_df["Alert_ID"].astype(str) == alert_id
        )

        if not matching.any():
            return "Alert ID was not found.", 404

        current_status = str(
            alerts_df.loc[
                matching, "Alert_Status"
            ].iloc[-1]
        ).strip().upper()

        expected_status = allowed_transitions.get(
            current_status
        )

        if (
            expected_status is None
            or new_status != expected_status
        ):

            return (
                f"Invalid status transition: "
                f"{current_status} to {new_status}.",
                400
            )

        # Update alert history
        alerts_df.loc[
            matching, "Alert_Status"
        ] = new_status

        alerts_df.to_csv(
            ALERT_HISTORY_PATH,
            index=False
        )

        # Update latest alerts if the alert exists there
        if os.path.exists(ALERT_PATH):

            latest_df = pd.read_csv(
                ALERT_PATH,
                dtype={"Alert_ID": str}
            )

            if (
                "Alert_ID" in latest_df.columns
                and "Alert_Status" in latest_df.columns
            ):

                latest_matching = (
                    latest_df["Alert_ID"].astype(str) == alert_id
                )

                if latest_matching.any():

                    latest_df.loc[
                        latest_matching, "Alert_Status"
                    ] = new_status

                    latest_df.to_csv(
                        ALERT_PATH,
                        index=False
                    )

        return redirect("/alerts")

    except Exception as error:

        app.logger.exception(
            "Unable to update alert status"
        )

        return (
            f"Unable to update alert status: {error}",
            500
        )


# =====================================
# DOWNLOAD PREDICTIONS
# =====================================

@app.route("/download")
def download():

    if not os.path.exists(OUTPUT_PATH):
        return "No prediction results available.", 404

    return send_file(
        OUTPUT_PATH,
        as_attachment=True,
        download_name="fraud_detection_results.csv"
    )


# =====================================
# DOWNLOAD INVESTIGATION REPORT
# =====================================

@app.route("/download-investigation")
def download_investigation():

    if not os.path.exists(INVESTIGATION_PATH):
        return "No investigation report available.", 404

    return send_file(
        INVESTIGATION_PATH,
        as_attachment=True,
        download_name="fraud_investigation_report.csv"
    )


# =====================================
# DOWNLOAD INVESTIGATION HISTORY
# =====================================

@app.route("/download-history")
def download_history():

    if not os.path.exists(HISTORY_PATH):
        return "No investigation history available.", 404

    return send_file(
        HISTORY_PATH,
        as_attachment=True,
        download_name="fraud_investigation_history.csv"
    )


# =====================================
# DOWNLOAD LATEST ALERTS
# =====================================

@app.route("/download-alerts")
def download_alerts():

    if not os.path.exists(ALERT_PATH):
        return "No latest alert report available.", 404

    return send_file(
        ALERT_PATH,
        as_attachment=True,
        download_name="latest_fraud_alerts.csv"
    )


# =====================================
# DOWNLOAD ALERT HISTORY
# =====================================

@app.route("/download-alert-history")
def download_alert_history():

    if not os.path.exists(ALERT_HISTORY_PATH):
        return "No alert history available.", 404

    return send_file(
        ALERT_HISTORY_PATH,
        as_attachment=True,
        download_name="fraud_alert_history.csv"
    )


# =====================================
# RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )