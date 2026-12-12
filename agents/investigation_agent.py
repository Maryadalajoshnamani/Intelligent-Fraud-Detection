
import os
import joblib
import numpy as np
import pandas as pd

from datetime import datetime
from tensorflow.keras.models import load_model


# ---------------------------------------
# PROJECT PATHS
# ---------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

PREDICTION_FILE = os.path.join(
    REPORT_DIR, "latest_predictions.csv"
)

INVESTIGATION_FILE = os.path.join(
    REPORT_DIR, "investigation_report.csv"
)

HISTORY_FILE = os.path.join(
    REPORT_DIR, "investigation_history.csv"
)

DATASET_FILE = os.path.join(
    DATA_DIR, "creditcard.csv"
)

RF_MODEL_FILE = os.path.join(
    MODEL_DIR, "random_forest_optimized.pkl"
)

ANN_MODEL_FILE = os.path.join(
    MODEL_DIR, "ann_fraud_model.keras"
)

SCALER_FILE = os.path.join(
    MODEL_DIR, "day5_scaler.pkl"
)

FEATURE_NAMES_FILE = os.path.join(
    MODEL_DIR, "day5_feature_names.pkl"
)

os.makedirs(REPORT_DIR, exist_ok=True)


# ---------------------------------------
# FRAUD INVESTIGATION AGENT
# ---------------------------------------

class FraudInvestigationAgent:

    def __init__(self):

        print("\nFraud Investigation Agent initialized.")

        self.random_forest_model = None
        self.ann_model = None
        self.scaler = None
        self.feature_names = None
        self.baseline_values = None

        self.explainability_ready = False

        self.load_explainability_resources()

    # -----------------------------------
    # LOAD EXPLAINABILITY RESOURCES
    # -----------------------------------

    def load_explainability_resources(self):

        try:

            print("\nLoading explainability resources...")

            required_files = [
                RF_MODEL_FILE,
                ANN_MODEL_FILE,
                SCALER_FILE,
                FEATURE_NAMES_FILE,
                DATASET_FILE
            ]

            missing_files = [
                path for path in required_files
                if not os.path.exists(path)
            ]

            if missing_files:

                raise FileNotFoundError(
                    "Missing required files: "
                    + ", ".join(missing_files)
                )

            self.random_forest_model = joblib.load(
                RF_MODEL_FILE
            )

            self.ann_model = load_model(
                ANN_MODEL_FILE
            )

            self.scaler = joblib.load(
                SCALER_FILE
            )

            self.feature_names = list(
                joblib.load(FEATURE_NAMES_FILE)
            )

            # Load only the model input columns.
            dataset = pd.read_csv(
                DATASET_FILE,
                usecols=lambda column: (
                    column in self.feature_names
                )
            )

            missing_features = [
                feature for feature in self.feature_names
                if feature not in dataset.columns
            ]

            if missing_features:

                raise ValueError(
                    "Dataset is missing features: "
                    + ", ".join(missing_features)
                )

            # Median values form the reference transaction.
            self.baseline_values = (
                dataset[self.feature_names]
                .median()
                .fillna(0)
            )

            self.explainability_ready = True

            print("Explainability resources loaded successfully.")

        except Exception as error:

            self.explainability_ready = False

            print(
                "\nExplainability resources could not be loaded:"
            )

            print(error)

            print(
                "Investigation will continue without "
                "feature-level explanations."
            )

    # -----------------------------------
    # LOAD PREDICTION DATA
    # -----------------------------------

    def load_predictions(self):

        if not os.path.exists(PREDICTION_FILE):

            raise FileNotFoundError(
                "Prediction file not found. "
                "Run a prediction from the Flask dashboard first."
            )

        data = pd.read_csv(PREDICTION_FILE)

        if data.empty:

            raise ValueError(
                "Prediction file contains no transactions."
            )

        required_columns = [
            "Fraud_Probability",
            "Prediction",
            "Risk_Level",
            "Model_Used",
            "Amount"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:

            raise ValueError(
                "Missing columns: "
                + ", ".join(missing_columns)
            )

        return data

    # -----------------------------------
    # CALCULATE RISK SCORE
    # -----------------------------------

    def calculate_risk_score(
        self,
        probability,
        prediction
    ):

        """
        Convert fraud probability into a score from 0 to 100.

        The score represents the model probability as a percentage.
        It is not modified based on the classification label.
        """

        score = round(float(probability) * 100, 2)

        return min(max(score, 0.0), 100.0)

    # -----------------------------------
    # ASSIGN INVESTIGATION PRIORITY
    # -----------------------------------

    def assign_priority(self, score):

        """
        LOW:    Below 30
        MEDIUM: 30 to below 70
        HIGH:   70 and above
        """

        if score >= 70:

            return "HIGH"

        elif score >= 30:

            return "MEDIUM"

        else:

            return "LOW"

    # -----------------------------------
    # GENERATE RISK EXPLANATION
    # -----------------------------------

    def generate_explanation(
        self,
        score,
        prediction,
        probability
    ):

        if prediction == "FRAUD":

            return (
                "The selected model classified this transaction "
                "as FRAUD. Human review is recommended."
            )

        elif score >= 70:

            return (
                "The transaction has a high fraud probability. "
                "Although the model's classification threshold "
                "was not crossed, urgent human review is recommended."
            )

        elif score >= 30:

            return (
                "The transaction has a medium fraud probability. "
                "Additional transaction context should be reviewed."
            )

        else:

            return (
                "The transaction has a low fraud probability "
                "according to the selected model."
            )

    # -----------------------------------
    # RECOMMEND INVESTIGATION ACTION
    # -----------------------------------

    def recommend_action(self, priority):

        if priority == "HIGH":

            return (
                "Prioritize manual investigation. Verify transaction "
                "details and relevant customer activity."
            )

        elif priority == "MEDIUM":

            return (
                "Perform enhanced review of transaction context "
                "and monitor for additional suspicious activity."
            )

        else:

            return (
                "No immediate investigation flag. Continue "
                "normal monitoring."
            )

    # -----------------------------------
    # PREPARE MODEL INPUT
    # -----------------------------------

    def prepare_model_input(self, dataframe):

        missing = [
            feature for feature in self.feature_names
            if feature not in dataframe.columns
        ]

        if missing:

            raise ValueError(
                "Transaction is missing model features: "
                + ", ".join(missing)
            )

        input_data = dataframe[
            self.feature_names
        ].copy()

        for column in self.feature_names:

            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="raise"
            )

        values = input_data.to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                "Transaction contains missing or infinite values."
            )

        input_data[["Time", "Amount"]] = (
            self.scaler.transform(
                input_data[["Time", "Amount"]]
            )
        )

        return input_data.to_numpy(dtype=np.float32)

    # -----------------------------------
    # GET MODEL FRAUD PROBABILITIES
    # -----------------------------------

    def get_model_probabilities(
        self,
        input_matrix,
        model_name
    ):

        model_name = str(model_name).strip().lower()

        if "random forest" in model_name:

            probabilities = (
                self.random_forest_model
                .predict_proba(input_matrix)[:, 1]
            )

        elif "artificial neural network" in model_name or "ann" in model_name:

            probabilities = self.ann_model.predict(
                input_matrix,
                verbose=0
            ).flatten()

        else:

            raise ValueError(
                "Unsupported model name: " + model_name
            )

        return np.asarray(
            probabilities,
            dtype=float
        )

    # -----------------------------------
    # FEATURE SENSITIVITY EXPLAINABILITY
    # -----------------------------------

    def explain_transaction_features(
        self,
        row
    ):

        """
        Local feature sensitivity analysis.

        Each feature is individually replaced with its
        dataset median. The change in model probability
        is measured.

        Positive impact:
        The current feature value raises the probability
        compared with its median reference value.

        Negative impact:
        The current feature value lowers the probability
        compared with its median reference value.

        This is a sensitivity analysis, not a causal explanation.
        """

        if not self.explainability_ready:

            return {
                "Top_Contributing_Features": "Unavailable",
                "Feature_Impact_Details": "Unavailable",
                "Feature_Explanation": (
                    "Feature-level explanation is unavailable."
                ),
                "Explainability_Method": "Unavailable"
            }

        try:

            model_name = row["Model_Used"]

            # Original transaction in raw feature format.
            original_data = pd.DataFrame(
                [
                    {
                        feature: row[feature]
                        for feature in self.feature_names
                    }
                ]
            )

            original_matrix = self.prepare_model_input(
                original_data
            )

            original_probability = (
                self.get_model_probabilities(
                    original_matrix,
                    model_name
                )[0]
            )

            # Create one copy for each feature.
            variants = pd.concat(
                [
                    original_data.copy()
                    for _ in self.feature_names
                ],
                ignore_index=True
            )

            # Change one feature at a time to its median.
            for index, feature in enumerate(
                self.feature_names
            ):

                variants.loc[
                    index, feature
                ] = self.baseline_values[feature]

            variant_matrix = self.prepare_model_input(
                variants
            )

            changed_probabilities = (
                self.get_model_probabilities(
                    variant_matrix,
                    model_name
                )
            )

            feature_impacts = []

            for index, feature in enumerate(
                self.feature_names
            ):

                impact = (
                    original_probability
                    - changed_probabilities[index]
                ) * 100

                feature_impacts.append({
                    "feature": feature,
                    "impact": float(impact)
                })

            # Sort by absolute probability change.
            feature_impacts.sort(
                key=lambda item: abs(item["impact"]),
                reverse=True
            )

            top_features = feature_impacts[:3]

            if not top_features:

                raise ValueError(
                    "No feature impacts were calculated."
                )

            feature_names = [
                item["feature"]
                for item in top_features
            ]

            impact_details = []

            for item in top_features:

                impact = item["impact"]

                direction = (
                    "raises"
                    if impact > 0
                    else "lowers"
                )

                impact_details.append(
                    f'{item["feature"]}: {direction} '
                    f'the probability by approximately '
                    f'{abs(impact):.2f} percentage points '
                    f'relative to its median reference.'
                )

            explanation = (
                "The largest feature sensitivities are: "
                + " ".join(impact_details)
            )

            return {
                "Top_Contributing_Features": ", ".join(
                    feature_names
                ),
                "Feature_Impact_Details": " | ".join(
                    impact_details
                ),
                "Feature_Explanation": explanation,
                "Explainability_Method": (
                    "Local median-reference feature sensitivity"
                )
            }

        except Exception as error:

            print(
                "\nFeature explanation error:",
                error
            )

            return {
                "Top_Contributing_Features": "Unavailable",
                "Feature_Impact_Details": "Unavailable",
                "Feature_Explanation": (
                    "Feature-level explanation could not be "
                    "calculated for this transaction."
                ),
                "Explainability_Method": "Unavailable"
            }

    # -----------------------------------
    # INVESTIGATE ONE TRANSACTION
    # -----------------------------------

    def investigate_transaction(
        self,
        row,
        transaction_number,
        investigation_time
    ):

        probability = float(
            row["Fraud_Probability"]
        )

        prediction = str(
            row["Prediction"]
        ).strip().upper()

        amount = float(
            row["Amount"]
        )

        model_name = str(
            row["Model_Used"]
        )

        if not 0 <= probability <= 1:

            raise ValueError(
                "Fraud probability must be between 0 and 1."
            )

        if prediction not in ["FRAUD", "LEGITIMATE"]:

            raise ValueError(
                "Unexpected prediction label: " + prediction
            )

        if pd.isna(amount) or amount < 0:

            raise ValueError(
                "Transaction amount must be a valid non-negative number."
            )

        # Calculate risk score.
        risk_score = self.calculate_risk_score(
            probability,
            prediction
        )

        # Assign investigation priority.
        priority = self.assign_priority(
            risk_score
        )

        # Generate general risk explanation.
        explanation = self.generate_explanation(
            risk_score,
            prediction,
            probability
        )

        # Generate feature-level explanation.
        feature_explanation = (
            self.explain_transaction_features(row)
        )

        # Recommend investigation action.
        action = self.recommend_action(
            priority
        )

        # Investigation status.
        if priority == "HIGH":

            status = "REVIEW REQUIRED"

        elif priority == "MEDIUM":

            status = "ENHANCED REVIEW"

        else:

            status = "NO IMMEDIATE FLAG"

        return {

            "Investigation_Time": investigation_time,

            "Transaction_ID": transaction_number,

            "Amount": round(amount, 2),

            "Fraud_Probability": round(
                probability, 4
            ),

            "Fraud_Probability_Percent": round(
                probability * 100, 2
            ),

            "Risk_Score": risk_score,

            "Model_Prediction": prediction,

            "Model_Used": model_name,

            "Investigation_Priority": priority,

            "Investigation_Status": status,

            "Investigation_Explanation": explanation,

            "Top_Contributing_Features": (
                feature_explanation[
                    "Top_Contributing_Features"
                ]
            ),

            "Feature_Impact_Details": (
                feature_explanation[
                    "Feature_Impact_Details"
                ]
            ),

            "Feature_Explanation": (
                feature_explanation[
                    "Feature_Explanation"
                ]
            ),

            "Explainability_Method": (
                feature_explanation[
                    "Explainability_Method"
                ]
            ),

            "Recommended_Action": action
        }

    # -----------------------------------
    # SAVE INVESTIGATION HISTORY
    # -----------------------------------

    def save_history(self, report):

        if os.path.exists(HISTORY_FILE):

            old_history = pd.read_csv(
                HISTORY_FILE
            )

            updated_history = pd.concat(
                [old_history, report],
                ignore_index=True
            )

        else:

            updated_history = report.copy()

        updated_history.to_csv(
            HISTORY_FILE,
            index=False
        )

        print("\nInvestigation history updated.")

    # -----------------------------------
    # RUN COMPLETE INVESTIGATION
    # -----------------------------------

    def run_investigation(self):

        print("\nLoading prediction results...")

        data = self.load_predictions()

        print("Total transactions:", len(data))

        investigation_time = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        investigation_results = []

        print("\nInvestigating transactions...")

        for index, row in data.iterrows():

            result = self.investigate_transaction(
                row,
                index + 1,
                investigation_time
            )

            investigation_results.append(result)

        report = pd.DataFrame(
            investigation_results
        )

        # Save latest investigation report.
        report.to_csv(
            INVESTIGATION_FILE,
            index=False
        )

        # Append this run to investigation history.
        self.save_history(report)

        # Summary.
        total = len(report)

        high = int(
            (
                report["Investigation_Priority"] == "HIGH"
            ).sum()
        )

        medium = int(
            (
                report["Investigation_Priority"] == "MEDIUM"
            ).sum()
        )

        low = int(
            (
                report["Investigation_Priority"] == "LOW"
            ).sum()
        )

        print("\n" + "=" * 55)

        print("ADVANCED FRAUD INVESTIGATION REPORT")

        print("=" * 55)

        print("Total Transactions:", total)

        print("High Priority:", high)

        print("Medium Priority:", medium)

        print("Low Priority:", low)

        print("\nInvestigation Details:")

        display_columns = [
            "Transaction_ID",
            "Fraud_Probability_Percent",
            "Risk_Score",
            "Model_Prediction",
            "Investigation_Priority",
            "Top_Contributing_Features"
        ]

        print(
            report[display_columns].to_string(
                index=False
            )
        )

        print("\nLatest report saved:")
        print(INVESTIGATION_FILE)

        print("\nHistory saved:")
        print(HISTORY_FILE)

        print("\nInvestigation completed.")

        return report


# ---------------------------------------
# MAIN PROGRAM
# ---------------------------------------

if __name__ == "__main__":

    agent = FraudInvestigationAgent()

    try:

        agent.run_investigation()

    except Exception as error:

        print("\nInvestigation Error:", error)
