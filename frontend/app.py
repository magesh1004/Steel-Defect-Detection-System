
import os
import requests
import pandas as pd
import streamlit as st

from PIL import Image
from io import BytesIO


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Steel Defect AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. LOAD EXTERNAL CSS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSS_PATH = os.path.join(
    BASE_DIR,
    "style.css"
)


def load_css():

    try:

        with open(CSS_PATH, "r", encoding="utf-8") as file:

            css = file.read()

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )

    except FileNotFoundError:

        st.warning("style.css file was not found.")


load_css()


# =====================================================
# 3. APPLICATION CONFIGURATION
# =====================================================

API_URL = "http://127.0.0.1:8000"

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]


# =====================================================
# 4. API FUNCTIONS
# =====================================================

def check_backend():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        return None


def get_history():

    try:

        response = requests.get(
            f"{API_URL}/history",
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        return None


def make_prediction(uploaded_file):

    try:

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type
            )
        }

        response = requests.post(
            f"{API_URL}/predict",
            files=files,
            timeout=60
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Prediction failed: {error}")

        return None


def get_prediction_details(prediction_id):

    try:

        response = requests.get(
            f"{API_URL}/history/{prediction_id}",
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        return None


def delete_prediction(prediction_id):

    try:

        response = requests.delete(
            f"{API_URL}/history/{prediction_id}",
            timeout=10
        )

        response.raise_for_status()

        return True

    except requests.RequestException as error:

        st.error(f"Unable to delete prediction: {error}")

        return False


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def format_class_name(class_name):

    return class_name.replace("_", " ").title()


def format_confidence(value):

    return f"{value * 100:.2f}%"


def display_prediction_table(history):

    if not history:
        st.info("No prediction history available.")
        return

    df = pd.DataFrame(history)

    display_df = df[
        [
            "id",
            "image_name",
            "predicted_class",
            "confidence",
            "created_at"
        ]
    ].copy()

    display_df["predicted_class"] = (
        display_df["predicted_class"].apply(format_class_name)
    )

    display_df["confidence"] = (
        display_df["confidence"].apply(format_confidence)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🔬 Steel Defect AI")

st.sidebar.caption(
    "Industrial Surface Defect Detection System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "New Prediction",
        "Prediction History"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### System Information")

st.sidebar.write("**AI Model:** ResNet50")

st.sidebar.write("**Backend:** FastAPI")

st.sidebar.write("**Database:** SQLite")

backend_status = check_backend()

if backend_status:

    st.sidebar.success("Backend Connected")

    st.sidebar.caption("Model: ResNet50")

else:

    st.sidebar.error("Backend Disconnected")

    st.sidebar.caption(
        "Start the FastAPI server to use predictions."
    )


# =====================================================
# 7. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.title("Steel Defect Detection Dashboard")

    st.write(
        "Monitor industrial steel surface defect "
        "classification using deep learning."
    )

    data = get_history()

    if data is None:

        st.warning(
            "Unable to connect to the backend. "
            "Please start the FastAPI server."
        )

    else:

        history = data["history"]

        total_predictions = data["total_predictions"]

        st.subheader("Application Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predictions",
            total_predictions
        )

        col2.metric(
            "Defect Categories",
            len(CLASSES)
        )

        col3.metric(
            "Selected Model",
            "ResNet50"
        )

        st.divider()

        st.subheader("Recent Predictions")

        if history:

            display_prediction_table(history)

            st.divider()

            st.subheader("Defect Distribution")

            df = pd.DataFrame(history)

            distribution = (
                df["predicted_class"]
                .value_counts()
                .reindex(CLASSES, fill_value=0)
            )

            distribution.index = [
                format_class_name(name)
                for name in distribution.index
            ]

            st.bar_chart(distribution)

        else:

            st.info(
                "No predictions have been made yet. "
                "Go to New Prediction to analyze an image."
            )


# =====================================================
# 8. NEW PREDICTION PAGE
# =====================================================

elif page == "New Prediction":

    st.title("Steel Surface Defect Prediction")

    st.write(
        "Upload a steel surface image to identify "
        "its defect category using ResNet50."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Steel Surface Image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG. Maximum size: 10 MB."
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.subheader("Uploaded Image")

            col1, col2 = st.columns([1, 1])

            with col1:

                st.image(
                    image,
                    caption=uploaded_file.name,
                    width=250
)

            with col2:

                st.markdown("### Image Information")

                st.write(
                    f"**Filename:** {uploaded_file.name}"
                )

                st.write(
                    f"**Dimensions:** {image.width} × {image.height}"
                )

                st.write(
                    f"**Format:** {uploaded_file.type}"
                )

                st.write(
                    f"**Size:** {len(uploaded_file.getvalue()) / 1024:.2f} KB"
                )

            st.divider()

            if st.button(
                "Analyze Steel Surface",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing image using ResNet50..."
                ):

                    result = make_prediction(uploaded_file)

                if result:

                    st.session_state["last_result"] = result

                    st.session_state["last_image_name"] = uploaded_file.name

                    st.success(
                        "Image analysis completed successfully!"
                    )

        except Exception as error:
            st.error(
                f"Error Type: {type(error).__name__}"
            )

            st.code(repr(error))

    # ---------------------------------------------
    # DISPLAY PREDICTION RESULT
    # ---------------------------------------------

    result = st.session_state.get("last_result")

    if result:

        st.divider()

        st.subheader("Prediction Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Defect",
            format_class_name(result["predicted_class"])
        )

        col2.metric(
            "Confidence Score",
            format_confidence(result["confidence"])
        )

        col3.metric(
            "Prediction ID",
            result["prediction_id"]
        )

        st.divider()

        st.subheader("Class Confidence Analysis")

        probabilities = result["probabilities"]

        probability_df = pd.DataFrame({
            "Defect Category": [
                format_class_name(name)
                for name in probabilities.keys()
            ],

            "Confidence (%)": [
                value * 100
                for value in probabilities.values()
            ]
        })

        probability_df = probability_df.sort_values(
            "Confidence (%)",
            ascending=False
        )

        st.bar_chart(
            probability_df.set_index("Defect Category"),
        )

        st.dataframe(
            probability_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Confidence represents the model's predicted probability. "
            "It is not a guarantee of prediction correctness."
        )


# =====================================================
# 9. PREDICTION HISTORY PAGE
# =====================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "View and manage previously generated predictions."
    )

    st.divider()

    data = get_history()

    if data is None:

        st.error(
            "Unable to retrieve prediction history. "
            "Check the backend connection."
        )

    else:

        history = data["history"]

        total = data["total_predictions"]

        st.metric(
            "Total Stored Predictions",
            total
        )

        st.divider()

        if history:

            st.subheader("All Predictions")

            display_prediction_table(history)

            st.divider()

            st.subheader("Manage Prediction Records")

            selected_id = st.number_input(
                "Enter Prediction ID",
                min_value=1,
                step=1
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "View Prediction Details",
                    use_container_width=True
                ):

                    details = get_prediction_details(
                        int(selected_id)
                    )

                    if details:

                        st.session_state["selected_details"] = details

                    else:

                        st.error("Prediction record not found.")

            with col2:

                if st.button(
                    "Delete Prediction",
                    use_container_width=True
                ):

                    st.session_state["confirm_delete_id"] = int(
                        selected_id
                    )

            # -------------------------------------
            # SHOW SELECTED DETAILS
            # -------------------------------------

            details = st.session_state.get("selected_details")

            if details:

                st.divider()

                st.subheader("Selected Prediction Details")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Prediction ID", details["id"])

                with col2:
                    st.metric(
                        "Detected Defect",
                        details["predicted_class"].replace("_", " ").title()
                    )

                with col3:
                    st.metric(
                        "Confidence",
                        f"{details['confidence'] * 100:.2f}%"
                    )

                st.divider()

                st.write("**Image Name:**", details["image_name"])
                st.write("**Prediction Date:**", details["created_at"])

                st.subheader("Class Probability Distribution")

                probability_data = {
                    name.replace("_", " ").title(): value * 100
                    for name, value in details["probabilities"].items()
                }

                st.bar_chart(probability_data)

                for name, value in probability_data.items():
                    st.write(f"**{name}:** {value:.4f}%")
                

            # -------------------------------------
            # DELETE CONFIRMATION
            # -------------------------------------

            delete_id = st.session_state.get("confirm_delete_id")

            if delete_id:

                st.warning(
                    f"Are you sure you want to delete prediction ID {delete_id}?"
                )

                confirm_col1, confirm_col2 = st.columns(2)

                with confirm_col1:

                    if st.button(
                        "Confirm Delete",
                        type="primary"
                    ):

                        if delete_prediction(delete_id):

                            st.session_state.pop(
                                "confirm_delete_id",
                                None
                            )

                            st.session_state.pop(
                                "selected_details",
                                None
                            )

                            st.success(
                                "Prediction deleted successfully."
                            )

                            st.rerun()

                with confirm_col2:

                    if st.button("Cancel"):

                        st.session_state.pop(
                            "confirm_delete_id",
                            None
                        )

                        st.rerun()

        else:

            st.info(
                "No prediction records found. "
                "Start by uploading an image."
            )


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:10px;">
        <p>
            Steel Defect AI |
            Powered by ResNet50, FastAPI and Streamlit
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
