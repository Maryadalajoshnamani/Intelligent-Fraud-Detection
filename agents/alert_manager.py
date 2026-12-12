
import os
import pandas as pd
from datetime import datetime


# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

REPORTS_DIR = os.path.join(BASE_DIR, "reports")

INVESTIGATION_FILE = os.path.join(
    REPORTS_DIR, "investigation_report.csv"
)

LATEST_ALERTS_FILE = os.path.join(
    REPORTS_DIR, "latest_alerts.csv"
)

ALERT_HISTORY_FILE = os.path.join(
    REPORTS_DIR, "alert_history.csv"
)


# =====================================
# ALERT COLUMNS
# =====================================

ALERT_COLUMNS = [
    "Alert_ID",
    "Alert_Time",
    "Investigation_Time",
    "Transaction_ID",
    "Amount",
    "Risk_Score",
    "Model_Prediction",
    "Investigation_Priority",
    "Alert_Severity",
    "Alert_Message",
    "Investigation_Explanation",
    "Recommended_Action",
    "Alert_Status"
]


class FraudAlertManager:

    def __init__(self):

        os.makedirs(REPORTS_DIR, exist_ok=True)

        print("Fraud Alert Manager initialized.")

    # =====================================
    # LOAD INVESTIGATION REPORT
    # =====================================

    def load_investigations(self):

        print("\nLoading investigation report...")

        if not os.path.exists(INVESTIGATION_FILE):

            raise FileNotFoundError(
                "Investigation report not found. "
                "Run investigation_agent.py first."
            )

        df = pd.read_csv(INVESTIGATION_FILE)

        if df.empty:
            raise ValueError("Investigation report is empty.")

        required_columns = [
            "Investigation_Time",
            "Transaction_ID",
            "Amount",
            "Risk_Score",
            "Model_Prediction",
            "Investigation_Priority",
            "Investigation_Explanation",
            "Recommended_Action"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        print(
            f"Investigation records loaded: {len(df)}"
        )

        return df

    # =====================================
    # NORMALIZE VALUES FOR DUPLICATE CHECK
    # =====================================

    def normalize_text(self, value):

        if pd.isna(value):
            return ""

        return str(value).strip().upper()

    def normalize_number(self, value):

        if pd.isna(value):
            return ""

        try:
            return round(float(value), 2)

        except (TypeError, ValueError):
            return str(value).strip()

    def normalize_transaction_id(self, value):

        if pd.isna(value):
            return ""

        text = str(value).strip()

        try:

            number = float(text)

            if number.is_integer():
                return str(int(number))

        except (ValueError, TypeError):
            pass

        return text.upper()

    # =====================================
    # CREATE DUPLICATE SIGNATURE
    # =====================================

    def get_alert_signature(self, row):

        """
        Identify an alert using stable transaction details.

        Investigation_Time is deliberately excluded because
        the same transaction can be investigated again later.

        This also supports older records whose
        Investigation_Time is empty.
        """

        return (

            self.normalize_transaction_id(
                row.get("Transaction_ID", "")
            ),

            self.normalize_number(
                row.get("Amount", "")
            ),

            self.normalize_number(
                row.get("Risk_Score", "")
            ),

            self.normalize_text(
                row.get("Model_Prediction", "")
            ),

            self.normalize_text(
                row.get("Investigation_Priority", "")
            )

        )

    # =====================================
    # CREATE ALERT
    # =====================================

    def create_alert(self, row):

        priority = self.normalize_text(
            row["Investigation_Priority"]
        )

        if priority == "HIGH":

            severity = "CRITICAL"

            message = (
                "CRITICAL ALERT: High-risk transaction "
                "requires immediate manual investigation."
            )

        elif priority == "MEDIUM":

            severity = "WARNING"

            message = (
                "WARNING ALERT: Medium-risk transaction "
                "requires enhanced review."
            )

        else:

            return None

        alert_time = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        alert_id = (
            f"ALERT-{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
            f"-{row['Transaction_ID']}"
        )

        return {

            "Alert_ID": alert_id,

            "Alert_Time": alert_time,

            "Investigation_Time": row["Investigation_Time"],

            "Transaction_ID": row["Transaction_ID"],

            "Amount": row["Amount"],

            "Risk_Score": row["Risk_Score"],

            "Model_Prediction": row["Model_Prediction"],

            "Investigation_Priority": priority,

            "Alert_Severity": severity,

            "Alert_Message": message,

            "Investigation_Explanation": (
                row["Investigation_Explanation"]
            ),

            "Recommended_Action": (
                row["Recommended_Action"]
            ),

            "Alert_Status": "OPEN"

        }

    # =====================================
    # LOAD EXISTING ALERT HISTORY
    # =====================================

    def load_alert_history(self):

        if not os.path.exists(ALERT_HISTORY_FILE):

            return pd.DataFrame(columns=ALERT_COLUMNS)

        history = pd.read_csv(ALERT_HISTORY_FILE)

        if history.empty:

            return pd.DataFrame(columns=ALERT_COLUMNS)

        required_columns = [
            "Alert_ID",
            "Alert_Time",
            "Transaction_ID",
            "Amount",
            "Risk_Score",
            "Model_Prediction",
            "Investigation_Priority",
            "Alert_Status"
        ]

        missing = [
            column for column in required_columns
            if column not in history.columns
        ]

        if missing:

            raise ValueError(
                "Alert history is missing columns: "
                + ", ".join(missing)
            )

        return history

    # =====================================
    # FIND MOST RECENT MATCHING ALERT
    # =====================================

    def build_existing_alert_lookup(self, history):

        lookup = {}

        if history.empty:
            return lookup

        history = history.copy()

        history["_parsed_time"] = pd.to_datetime(
            history["Alert_Time"],
            errors="coerce"
        )

        history = history.sort_values(
            by="_parsed_time",
            na_position="first"
        )

        for _, row in history.iterrows():

            signature = self.get_alert_signature(row)

            if not signature[0]:
                continue

            # Later records replace earlier records for lookup.
            # The original history itself is never deleted.
            lookup[signature] = row.drop(
                labels=["_parsed_time"],
                errors="ignore"
            ).to_dict()

        return lookup

    # =====================================
    # GENERATE ALERTS
    # =====================================

    def generate_alerts(self, investigations):

        print("\nGenerating fraud alerts...")

        old_history = self.load_alert_history()

        existing_alerts = self.build_existing_alert_lookup(
            old_history
        )

        latest_alert_records = []

        new_alert_records = []

        seen_signatures = set()

        duplicate_count = 0

        # ---------------------------------
        # PROCESS CURRENT INVESTIGATIONS
        # ---------------------------------

        for _, row in investigations.iterrows():

            alert = self.create_alert(row)

            if alert is None:
                continue

            signature = self.get_alert_signature(alert)

            if not signature[0]:
                print("Skipping alert with missing transaction ID.")
                continue

            # Prevent duplicate rows inside the same batch
            if signature in seen_signatures:

                duplicate_count += 1

                print(
                    "Duplicate candidate skipped for transaction:",
                    alert["Transaction_ID"]
                )

                continue

            seen_signatures.add(signature)

            # ---------------------------------
            # CHECK PREVIOUS ALERT HISTORY
            # ---------------------------------

            if signature in existing_alerts:

                duplicate_count += 1

                previous_alert = existing_alerts[signature]

                # Reuse existing alert ID and status.
                # Do not reset RESOLVED alerts to OPEN.
                latest_alert_records.append(
                    previous_alert
                )

                print(
                    "Existing alert reused for transaction:",
                    alert["Transaction_ID"],
                    "| Status:",
                    previous_alert.get("Alert_Status", "UNKNOWN")
                )

            else:

                # This is a genuinely new alert
                latest_alert_records.append(alert)

                new_alert_records.append(alert)

                # Add it to lookup so another matching candidate
                # in this same run cannot create another alert.
                existing_alerts[signature] = alert

        # =====================================
        # CREATE LATEST ALERT REPORT
        # =====================================

        latest_alerts = pd.DataFrame(
            latest_alert_records
        )

        if latest_alerts.empty:

            latest_alerts = pd.DataFrame(
                columns=ALERT_COLUMNS
            )

        else:

            for column in ALERT_COLUMNS:

                if column not in latest_alerts.columns:
                    latest_alerts[column] = ""

            latest_alerts = latest_alerts[
                ALERT_COLUMNS
            ]

        latest_alerts.to_csv(
            LATEST_ALERTS_FILE,
            index=False
        )

        # =====================================
        # APPEND ONLY NEW ALERTS
        # =====================================

        if new_alert_records:

            new_alerts_df = pd.DataFrame(
                new_alert_records
            )

            if old_history.empty:

                updated_history = new_alerts_df

            else:

                updated_history = pd.concat(
                    [
                        old_history,
                        new_alerts_df
                    ],
                    ignore_index=True,
                    sort=False
                )

            updated_history.to_csv(
                ALERT_HISTORY_FILE,
                index=False
            )

            print(
                "New alerts added to history:",
                len(new_alerts_df)
            )

        else:

            print(
                "No new alerts. Duplicate alerts were prevented."
            )

        print(
            "Duplicate alerts skipped:",
            duplicate_count
        )

        print(
            "Current investigation alerts:",
            len(latest_alerts)
        )

        return latest_alerts

    # =====================================
    # DISPLAY SUMMARY
    # =====================================

    def display_summary(self, alerts_df):

        print("\n" + "=" * 55)

        print("FRAUD ALERT GENERATION REPORT")

        print("=" * 55)

        print(
            f"Total Alerts Generated: {len(alerts_df)}"
        )

        if alerts_df.empty:

            print(
                "No HIGH or MEDIUM priority alerts found."
            )

        else:

            critical_count = (
                alerts_df["Alert_Severity"] == "CRITICAL"
            ).sum()

            warning_count = (
                alerts_df["Alert_Severity"] == "WARNING"
            ).sum()

            print(
                f"Critical Alerts: {critical_count}"
            )

            print(
                f"Warning Alerts: {warning_count}"
            )

            print("\nAlert Details:\n")

            print(
                alerts_df[
                    [
                        "Transaction_ID",
                        "Risk_Score",
                        "Investigation_Priority",
                        "Alert_Severity",
                        "Alert_Status"
                    ]
                ].to_string(index=False)
            )

        print("\nLatest alerts saved:")

        print(LATEST_ALERTS_FILE)

        print("\nAlert history saved:")

        print(ALERT_HISTORY_FILE)

    # =====================================
    # RUN ALERT MANAGER
    # =====================================

    def run(self):

        investigations = self.load_investigations()

        alerts_df = self.generate_alerts(
            investigations
        )

        self.display_summary(alerts_df)


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    try:

        agent = FraudAlertManager()

        agent.run()

    except Exception as error:

        print(f"\nError: {error}")
