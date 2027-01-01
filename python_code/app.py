import streamlit as st
import pandas as pd
import os
import joblib

# ==========================================================
# PHARMAGUIDE AI
# ==========================================================

st.set_page_config(
    page_title="PharmaGuide AI",
    page_icon="🧬",
    layout="wide"
)

DATA_PATH = "../dataset/cleaned_pharmacogenomic_dataset.csv"
GRAPH_FOLDER = "../graphs"

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()
# ==========================================================
# LOAD EXPERIMENT 3 - THRESHOLD OPTIMIZED MODEL
# ==========================================================

EXP3_PATH = "../ml_models/experiment_3"

MODEL_PATH = os.path.join(EXP3_PATH, "threshold_model.pkl")
VECTORIZER_PATH = os.path.join(EXP3_PATH, "threshold_vectorizer.pkl")
LABEL_PATH = os.path.join(EXP3_PATH, "label_encoder.pkl")
THRESHOLD_PATH = os.path.join(EXP3_PATH, "thresholds.pkl")

ml_model = None
ml_vectorizer = None
ml_label_encoder = None
ml_thresholds = None

try:
    if (
        os.path.exists(MODEL_PATH)
        and os.path.exists(VECTORIZER_PATH)
        and os.path.exists(LABEL_PATH)
        and os.path.exists(THRESHOLD_PATH)
    ):
        ml_model = joblib.load(MODEL_PATH)
        ml_vectorizer = joblib.load(VECTORIZER_PATH)
        ml_label_encoder = joblib.load(LABEL_PATH)
        ml_thresholds = joblib.load(THRESHOLD_PATH)

        st.success("Experiment 3 model loaded successfully!")

    else:
        st.warning("Experiment 3 model files not found.")

except Exception as e:
    st.warning(f"Experiment 3 model loading error: {e}")
# ==========================================================
# CUSTOM DESIGN - TEXT VISIBILITY FIX
# ==========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F7F5FC;
    color: #302B3D;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #262633;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Main headings */
h1, h2, h3, h4, h5 {
    color: #514078 !important;
}

/* All normal text */
p, span, label, li, div {
    color: #393344;
}

/* Metrics cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DDD3F0;
    padding: 18px;
    border-radius: 14px;
}

/* Metric labels */
[data-testid="stMetricLabel"] p {
    color: #625875 !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #514078 !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E2D9F0;
    border-radius: 12px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #514078 !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
}

/* Alerts */
[data-testid="stAlert"] p {
    color: #34303D !important;
}

/* Info boxes */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Selectbox text */
div[data-baseweb="select"] * {
    color: #333333 !important;
}

/* Graph text */
.js-plotly-plot text {
    fill: #333333 !important;
}

</style>
""", unsafe_allow_html=True)
# ==========================================================
# HEADER
# ==========================================================

st.markdown("# 🧬 PharmaGuide AI")

st.markdown(
    "### Explainable Pharmacogenomic Risk Advisor"
)

st.write(
    "An evidence-based research prototype exploring CYP2C19 genetic "
    "variation and its relationship with Citalopram and Escitalopram."
)

st.info(
    "Evidence displayed in this application is retrieved from the "
    "ClinPGx pharmacogenomic annotation dataset."
)

# ==========================================================
# SIDEBAR INPUTS
# ==========================================================

st.sidebar.title("🧪 Patient Profile")

drug = st.sidebar.selectbox(
    "Select Medication",
    ["citalopram", "escitalopram"]
)

st.sidebar.markdown("### CYP2C19 Genotype")

allele_options = ["*1", "*2", "*3", "*17", "*4"]

allele1 = st.sidebar.selectbox(
    "Allele 1",
    allele_options,
    index=0
)

allele2 = st.sidebar.selectbox(
    "Allele 2",
    allele_options,
    index=0
)

genotype = f"{allele1}/{allele2}"

category = st.sidebar.selectbox(
    "Evidence Category",
    [
        "All categories",
        "Metabolism/PK",
        "Toxicity",
        "Efficacy"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Research prototype — not a clinical prescription tool."
)


# ==========================================================
# GENOTYPE INTERPRETATION
# ==========================================================

genotype_key = tuple(sorted([allele1, allele2]))

phenotype_lookup = {
    ("*1", "*1"): "Normal Metabolizer",

    ("*1", "*17"): "Rapid Metabolizer",
    ("*17", "*17"): "Ultrarapid Metabolizer",

    ("*1", "*2"): "Intermediate Metabolizer",
    ("*1", "*3"): "Intermediate Metabolizer",
    ("*1", "*4"): "Intermediate Metabolizer",
    ("*2", "*17"): "Intermediate Metabolizer",
    ("*3", "*17"): "Intermediate Metabolizer",
    ("*4", "*17"): "Intermediate Metabolizer",

    ("*2", "*2"): "Poor Metabolizer",
    ("*2", "*3"): "Poor Metabolizer",
    ("*2", "*4"): "Poor Metabolizer",
    ("*3", "*3"): "Poor Metabolizer",
    ("*3", "*4"): "Poor Metabolizer",
    ("*4", "*4"): "Poor Metabolizer"
}

phenotype = phenotype_lookup.get(
    genotype_key,
    "Unclassified Genotype"
)

phenotype_descriptions = {
    "Poor Metabolizer":
        "Reduced CYP2C19 metabolic function is expected.",

    "Intermediate Metabolizer":
        "CYP2C19 metabolic function is expected to be reduced.",

    "Normal Metabolizer":
        "CYP2C19 metabolic function is expected to be normal.",

    "Rapid Metabolizer":
        "CYP2C19 metabolic function is expected to be increased.",

    "Ultrarapid Metabolizer":
        "CYP2C19 metabolic function is expected to be substantially increased.",

    "Unclassified Genotype":
        "The selected genotype is not classified in this prototype."
}

phenotype_description = phenotype_descriptions.get(
    phenotype,
    "No interpretation available."
)

# ==========================================================
# FILTER DATA
# ==========================================================

filtered = df[
    df["Drug"].astype(str).str.lower() == drug.lower()
].copy()

if category != "All categories":
    filtered = filtered[
        filtered["Evidence_Category"] == category
    ]
# ==========================================================
# FILTER DATA - MUST BE BEFORE len(filtered)
# ==========================================================

filtered = df[
    df["Drug"].astype(str).str.lower() == drug.lower()
].copy()

if category != "All categories":
    filtered = filtered[
        filtered["Evidence_Category"] == category
    ]
# ==========================================================
# GENOTYPE DASHBOARD
# ==========================================================

st.divider()

st.subheader("🧬 Genotype Interpretation")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Selected Genotype",
        genotype
    )

with col2:
    st.metric(
        "Predicted Phenotype",
        phenotype
    )

st.info(phenotype_description)

st.warning(
    "Genotype interpretation is a simplified research mapping. "
    "It is not a validated clinical translation system. "
    "Clinical interpretation requires confirmation using current "
    "pharmacogenomic standards."
)

# ==========================================================
# DRUG OVERVIEW
# ==========================================================

st.divider()

st.subheader("💊 Selected Medication")

st.markdown(f"## {drug.capitalize()}")

st.write(
    "CYP2C19 is involved in the metabolism of this medication. "
    "Genetic variation in CYP2C19 may influence medication exposure."
)
# ==========================================================
# CPIC GUIDELINE INTERPRETATION
# ==========================================================

st.divider()

st.subheader("📋 CPIC Guideline Interpretation")

st.caption(
    "Based on the 2023 CPIC serotonin-reuptake inhibitor guideline."
)

cpic_guidance = {
    "Ultrarapid Metabolizer": {
        "summary": "Increased metabolism may result in lower drug exposure and reduced probability of benefit.",
        "recommendation": (
            "CPIC recommends considering an alternative antidepressant "
            "not predominantly metabolized by CYP2C19. If the selected "
            "medication is clinically appropriate and efficacy is inadequate "
            "at standard maintenance dosing, further titration may be considered "
            "by the treating clinician."
        ),
        "strength": "Strong"
    },

    "Rapid Metabolizer": {
        "summary": "Increased metabolism may lower medication exposure.",
        "recommendation": (
            "Initiate with the recommended starting dose. If response is "
            "inadequate at standard maintenance dosing, consider titration "
            "or an alternative medication."
        ),
        "strength": "Optional"
    },

    "Normal Metabolizer": {
        "summary": "Expected CYP2C19 metabolism is normal.",
        "recommendation": (
            "Initiate treatment using the recommended standard starting dose."
        ),
        "strength": "Strong"
    },

    "Intermediate Metabolizer": {
        "summary": "Reduced metabolism may increase medication exposure and side-effect probability.",
        "recommendation": (
            "Consider slower titration and a lower maintenance dose "
            "compared with normal metabolizers."
        ),
        "strength": "Moderate"
    },

    "Poor Metabolizer": {
        "summary": "Reduced metabolism may result in higher medication exposure and increased adverse-effect risk.",
        "recommendation": (
            "Consider an alternative antidepressant not predominantly "
            "metabolized by CYP2C19. If the medication is clinically "
            "appropriate, guideline considerations include a lower starting "
            "dose, slower titration, and reduced maintenance dose."
        ),
        "strength": "Strong"
    }
}

guideline = cpic_guidance.get(phenotype)

if guideline:

    st.markdown("### Selected Phenotype")

    st.success(phenotype)

    st.markdown("### Pharmacokinetic Implication")

    st.write(guideline["summary"])

    st.markdown("### Guideline Recommendation Summary")

    st.write(guideline["recommendation"])

    st.markdown(
        f"**CPIC recommendation strength: "
        f"{guideline['strength']}**"
    )

else:

    st.warning(
        "No CPIC interpretation is available for this genotype "
        "in the current prototype."
    )

st.info(
    "This panel summarizes published guidelines. It is not a prescription, "
    "individualized dosage calculation, or substitute for professional "
    "clinical judgment."
)

st.markdown(
    "[View the official 2023 CPIC guideline](https://doi.org/10.1002/cpt.2903)"
)
# ==========================================================
# PERSONALIZED PHARMACOGENOMIC GUIDANCE
# ==========================================================

st.divider()

st.subheader("🩺 Personalized Pharmacogenomic Guidance")

st.write(
    "This module combines the selected medication, CYP2C19 genotype, "
    "predicted metabolizer phenotype, and pharmacogenomic guideline "
    "information to generate a structured patient-specific assessment."
)

# Patient profile
st.markdown("### Patient Profile")

patient_col1, patient_col2, patient_col3 = st.columns(3)

with patient_col1:
    st.metric("Selected Drug", drug.capitalize())

with patient_col2:
    st.metric("CYP2C19 Genotype", genotype)

with patient_col3:
    st.metric("Metabolizer Status", phenotype)

# Risk interpretation
st.markdown("### Pharmacogenomic Assessment")

risk_assessment = {
    "Poor Metabolizer": {
        "level": "Potentially Increased Drug Exposure",
        "description": (
            "Reduced CYP2C19 metabolic activity may result in increased "
            "exposure to the selected medication and a greater possibility "
            "of concentration-related adverse effects."
        )
    },

    "Intermediate Metabolizer": {
        "level": "Altered Drug Metabolism",
        "description": (
            "Reduced CYP2C19 activity may affect medication clearance "
            "and drug exposure. Individual tolerability and response "
            "require clinical assessment."
        )
    },

    "Normal Metabolizer": {
        "level": "Expected Normal Metabolic Activity",
        "description": (
            "CYP2C19 metabolic activity is expected to be within the "
            "normal range. Genetic status alone does not guarantee "
            "therapeutic response or absence of adverse effects."
        )
    },

    "Rapid Metabolizer": {
        "level": "Potentially Reduced Drug Exposure",
        "description": (
            "Increased CYP2C19 activity may lead to lower medication "
            "exposure, potentially affecting therapeutic response."
        )
    },

    "Ultrarapid Metabolizer": {
        "level": "Potentially Reduced Drug Exposure",
        "description": (
            "Substantially increased CYP2C19 activity may reduce "
            "medication exposure and may affect treatment effectiveness."
        )
    },

    "Unclassified Genotype": {
        "level": "Unclassified Pharmacogenomic Profile",
        "description": (
            "The selected allele combination is not classified by "
            "the current simplified prototype."
        )
    }
}

assessment = risk_assessment.get(
    phenotype,
    risk_assessment["Unclassified Genotype"]
)

st.info(f"**Assessment:** {assessment['level']}")

st.write(assessment["description"])

# Guideline-based guidance
st.markdown("### Guideline-Based Clinical Considerations")

if guideline:

    st.write(guideline["recommendation"])

else:

    st.warning(
        "No guideline interpretation is available for the "
        "selected genotype in this prototype."
    )

# Personalized summary
st.markdown("### Patient-Specific Summary")

summary = (
    f"For the selected medication {drug.capitalize()}, the selected "
    f"CYP2C19 genotype is {genotype}, corresponding to the prototype "
    f"phenotype classification of {phenotype}. "
    f"{assessment['description']}"
)

st.write(summary)

st.caption(
    "This assessment combines genotype interpretation and guideline "
    "summaries. It is not generated from a trained patient-outcome "
    "prediction model."
)

st.warning(
    "This prototype does not calculate an individualized dose or "
    "predict a patient's clinical response. Medication decisions require "
    "a qualified healthcare professional and consideration of other "
    "clinical factors."
)


# ==========================================================
# ML EVIDENCE CLASSIFICATION
# ==========================================================

st.divider()

st.subheader("🤖 ML Pharmacogenomic Evidence Classifier")

st.write(
    "This trained machine-learning model classifies pharmacogenomic "
    "annotation evidence into relevant evidence categories using text-based features."
)

if (
    ml_model is not None
    and ml_vectorizer is not None
    and ml_label_encoder is not None
    and ml_thresholds is not None
):

    with st.expander("Enter annotation for ML classification", expanded=True):

        ml_gene = st.text_input(
            "Gene",
            value="CYP2C19",
            key="ml_gene"
        )

        ml_drug = st.text_input(
            "Drug",
            value=drug,
            key="ml_drug"
        )

        ml_genotype = st.text_input(
            "Genotype",
            value=genotype,
            key="ml_genotype"
        )

        ml_phenotypes = st.text_input(
            "Phenotype description",
            value=phenotype,
            key="ml_phenotypes"
        )

        ml_annotation = st.text_area(
            "Pharmacogenomic annotation text",
            placeholder="Enter pharmacogenomic evidence or annotation text...",
            key="ml_annotation"
        )

        if st.button("🔍 Classify Evidence", key="ml_predict"):

            if ml_annotation.strip():

                input_text = (
                    f"Gene: {ml_gene} "
                    f"Drugs: {ml_drug} "
                    f"Genotype: {ml_genotype} "
                    f"Phenotypes: {ml_phenotypes} "
                    f"Annotation: {ml_annotation}"
                )

                # ==================================================
                # EXPERIMENT 3 - THRESHOLD-BASED PREDICTION
                # ==================================================

                input_vector = ml_vectorizer.transform([input_text])

                probabilities = ml_model.predict_proba(input_vector)[0]

                predicted_categories = ml_label_encoder.classes_[
                    probabilities >= ml_thresholds
                ]

                st.success("Experiment 3 classification completed!")

                st.markdown("### Predicted Evidence Categories")

                if len(predicted_categories) > 0:

                    for predicted_category in predicted_categories:
                        st.write(f"✅ {predicted_category}")

                else:

                    st.info("No category was predicted.")

                # ==================================================
                # EXPLAINABLE AI - FEATURE CONTRIBUTIONS
                # ==================================================

                st.markdown("### 🧠 Explainable AI – Prediction Factors")

                tfidf_vectorizer = ml_vectorizer
                classifier = ml_model

                feature_names = tfidf_vectorizer.get_feature_names_out()
                tfidf_vector = tfidf_vectorizer.transform([input_text])

                for category in predicted_categories:

                    category_index = list(
                        ml_label_encoder.classes_
                    ).index(category)

                    coefficients = classifier.estimators_[
                        category_index
                    ].coef_[0]

                    contributions = (
                        tfidf_vector.multiply(coefficients)
                        .toarray()
                        .flatten()
                    )

                    positive_indices = contributions.argsort()[::-1]

                    positive_indices = [
                        i for i in positive_indices
                        if contributions[i] > 0
                    ][:10]

                    if positive_indices:

                        explanation_df = pd.DataFrame({
                            "Feature": feature_names[positive_indices],
                            "Contribution": contributions[positive_indices]
                        })

                        st.markdown(
                            f"#### Factors supporting: {category}"
                        )

                        st.dataframe(
                            explanation_df,
                            hide_index=True,
                            use_container_width=True
                        )

                        st.bar_chart(
                            explanation_df.set_index("Feature")[
                                "Contribution"
                            ]
                        )

                    else:

                        st.info(
                            f"No positive feature contributions found "
                            f"for {category}."
                        )

                st.caption(
                    "Feature contributions indicate which text features "
                    "influenced the model's classification. They do not "
                    "represent causal relationships or clinical risk."
                )

                # ==================================================
                # CATEGORY SCORE ANALYSIS
                # ==================================================

                st.markdown("### 📊 Category Score Analysis")

                score_df = pd.DataFrame({
                    "Evidence Category": ml_label_encoder.classes_,
                    "Model Score": probabilities,
                    "Optimized Threshold": ml_thresholds,
                    "Predicted": probabilities >= ml_thresholds
                })

                score_df = score_df.sort_values(
                    by="Model Score",
                    ascending=False
                )

                st.dataframe(
                    score_df,
                    hide_index=True,
                    use_container_width=True
                )

                st.bar_chart(
                    score_df.set_index("Evidence Category")["Model Score"]
                )

            else:

                st.warning("Please enter annotation text.")

else:

    st.warning("Experiment 3 model files could not be loaded.")


             
# ----------------------------------------------------------
# METRICS
# ==========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Annotations Displayed",
        len(filtered)
    )

with col2:
    st.metric(
        "Medication",
        drug.capitalize()
    )

with col3:
    st.metric(
        "Evidence Categories",
        filtered["Evidence_Category"].nunique()
        if not filtered.empty else 0
    )

# ==========================================================
# EVIDENCE OVERVIEW
# ==========================================================

st.divider()

st.subheader("📊 Evidence Overview")

if not filtered.empty:

    evidence_counts = (
        filtered["Evidence_Category"]
        .value_counts()
    )

    st.bar_chart(evidence_counts)

else:

    st.warning(
        "No evidence records were found for this selection."
    )
# ==========================================================
# EXPLAINABLE PHARMACOGENOMIC EVIDENCE
# ==========================================================

st.divider()

st.subheader("🧠 Explainable Evidence Analysis")

st.write(
    "This module explains the pharmacogenomic evidence associated "
    "with the selected medication and CYP2C19 genotype using "
    "real ClinPGx annotations."
)

# Find CYP2C19 evidence for the selected drug
explain_df = filtered.copy()

if "Gene" in explain_df.columns:
    explain_df = explain_df[
        explain_df["Gene"].astype(str).str.upper() == "CYP2C19"
    ]

# Match either selected allele
selected_alleles = [allele1, allele2]

if "Allele" in explain_df.columns:
    explain_df = explain_df[
        explain_df["Allele"].astype(str).isin(selected_alleles)
    ]

if not explain_df.empty:

    st.success(
        f"Evidence found for {drug.capitalize()} and "
        f"the selected CYP2C19 genotype: {genotype}"
    )

    st.markdown("### Evidence-based explanation")

    st.write(
        f"**Selected medication:** {drug.capitalize()}"
    )

    st.write(
        f"**Selected genotype:** {genotype}"
    )

    st.write(
        f"**Predicted phenotype:** {phenotype}"
    )

    st.write(
        "**Gene examined:** CYP2C19"
    )

    st.write(
        "The displayed annotations describe reported "
        "pharmacogenomic associations involving CYP2C19. "
        "The interpretation depends on the annotation type "
        "and its supporting evidence."
    )

    st.markdown("### Relevant annotation records")

    for _, evidence_row in explain_df.iterrows():

        with st.expander(
            f"{evidence_row.get('Allele', 'Allele')} — "
            f"{evidence_row.get('Evidence_Category', 'Evidence')}"
        ):

            st.write(
                "**Gene:**",
                evidence_row.get("Gene", "Not available")
            )

            st.write(
                "**Allele:**",
                evidence_row.get("Allele", "Not available")
            )

            st.write(
                "**Medication:**",
                evidence_row.get("Drug", "Not available")
            )

            st.write(
                "**Evidence category:**",
                evidence_row.get(
                    "Evidence_Category",
                "Not available"
            )
            )

            st.markdown("**Annotation interpretation**")

            st.write(
                evidence_row.get(
                    "Evidence_Description",
                    "No annotation description available."
                )
            )

    st.caption(
        "Explanation generated from retrieved research annotations. "
        "It is not a machine-learning prediction of an individual "
        "patient's treatment response."
    )

else:

    st.warning(
        "No matching CYP2C19 annotation was found for the "
        "selected medication and allele combination. "
        "This does not mean that no pharmacogenomic relationship exists."
    )

# ==========================================================
# EVIDENCE DETAILS
# ==========================================================

st.divider()

st.subheader("🔍 Pharmacogenomic Evidence")

if not filtered.empty:

    for _, row in filtered.iterrows():

        with st.expander(
            f"{row['Allele']} | {row['Evidence_Category']}"
        ):

            st.markdown(
                f"**Gene:** {row['Gene']}"
            )

            st.markdown(
                f"**Allele:** {row['Allele']}"
            )

            st.markdown(
                f"**Medication:** {row['Drug']}"
            )

            st.markdown(
                f"**Evidence Category:** "
                f"{row['Evidence_Category']}"
            )

            st.markdown("#### Evidence Interpretation")

            st.write(
                row["Evidence_Description"]
            )

else:

    st.info(
        "Try another medication or evidence category."
    )

# ==========================================================
# DATA TABLE
# ==========================================================

st.divider()

st.subheader("📁 Research Dataset")

if not filtered.empty:

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

# ==========================================================
# RESEARCH GRAPHS
# ==========================================================

st.divider()

st.subheader("📈 Research Visualizations")

graphs = {
    "Drug Distribution": "drug_distribution.png",
    "Evidence Categories": "evidence_categories.png",
    "Allele Distribution": "allele_distribution.png"
}

for title, filename in graphs.items():

    filepath = os.path.join(
        GRAPH_FOLDER,
        filename
    )

    if os.path.exists(filepath):

        with st.expander(title):

            st.image(
                filepath,
                use_container_width=True
            )

# ==========================================================
# DISCLAIMER
# ==========================================================

st.divider()

st.warning("""
### ⚕️ Research Disclaimer

PharmaGuide AI is an educational research prototype.

The application presents pharmacogenomic annotations and a
simplified genotype interpretation. It does not provide a
validated individual clinical risk prediction.

The annotation dataset does not contain individual patient
treatment outcomes.

This application does not prescribe medication or calculate
dosage and must not replace professional medical assessment.

Clinical decisions must be made by qualified healthcare
professionals using current guidelines and complete clinical
information.
""")

st.caption(
    "PharmaGuide AI | Pharmacogenomics Research Prototype"
)
