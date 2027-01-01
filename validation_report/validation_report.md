\# PharmaGuide AI

\## Machine Learning Model Validation Report



\*\*Project Title:\*\* Explainable Pharmacogenomic Risk Advisor: A Unified Drug-Aware Machine Learning Framework for Personalized Dosage and Risk Prediction



\*\*Model:\*\* Experiment 3 – Threshold-Optimized TF-IDF + One-vs-Rest Logistic Regression



\*\*Validation Date:\*\* 21 November 2026



\---



\### 1. Objective



The objective of this validation is to evaluate the behavior of the Experiment 3 classification model integrated into PharmaGuide AI. Testing focuses on evidence category prediction, handling of irrelevant input, handling of empty input, ambiguous annotations, negation, and multi-label classification.



\### 2. Model Overview



The model uses TF-IDF text features and One-vs-Rest Logistic Regression to classify pharmacogenomic annotations into six evidence categories:



\- Dosage

\- Efficacy

\- Metabolism/PK

\- Other

\- PD

\- Toxicity



Optimized classification thresholds are applied independently to each category to support multi-label prediction.



\### 3. Validation Scope



The validation focuses on:



\- Classification behavior

\- Input handling

\- Threshold-based category selection

\- Multi-label prediction

\- Explainable feature contributions



This validation is exploratory and does not establish clinical accuracy, patient-level drug response prediction, or clinical safety.



\### 4. Validation Results



Results will be documented based on observed app outputs and verified test cases.



\## 5. Functional and Robustness Testing



\### 5.1 Empty Input Test



\*\*Input:\*\* Empty annotation text.



\*\*Observed Output:\*\* The application displayed "Please enter the annotation."



\*\*Result:\*\* PASS



\*\*Observation:\*\* The application handled empty input without attempting classification.



\---



\### 5.2 Irrelevant Text Test



\*\*Input:\*\* "The weather is sunny today and I went for a walk."



\*\*Observed Output:\*\* No category was predicted.



\*\*Result:\*\* PASS



\*\*Observation:\*\* All category scores remained below their optimized classification thresholds. This indicates that the model rejected this particular unrelated input.



\---



\### 5.3 Ambiguous Evidence Test



\*\*Input:\*\* An annotation containing reduced citalopram metabolism, increased drug exposure, uncertainty regarding adverse effects, and no clear recommendation for dose adjustment.



\*\*Observed Output:\*\* Metabolism/PK was predicted.



\*\*Result:\*\* PARTIAL PASS



\*\*Observation:\*\* The model detected metabolism-related evidence while other categories remained below their classification thresholds.



\---



\### 5.4 Negation Test



\*\*Input:\*\* An annotation explicitly stating that there was no evidence of increased toxicity and no dose adjustment was recommended based on the annotation.



\*\*Observed Output:\*\* No category was predicted.



\*\*Result:\*\* PASS



\*\*Observation:\*\* None of the six category scores exceeded its optimized threshold. This result is consistent with the intended rejection behavior, although it does not independently prove semantic understanding of negation.



\---



\### 5.5 Strong Multi-Label Evidence Test



\*\*Input:\*\* An annotation describing reduced citalopram metabolism, increased plasma concentrations, adverse reactions, and a reduced starting dose to minimize toxicity.



\*\*Observed Output:\*\* Metabolism/PK and Toxicity were detected.



\*\*Result:\*\* PASS



\*\*Observation:\*\* The classifier identified multiple relevant evidence categories from a single annotation. Explainable AI feature contributions were also displayed for both predicted categories.



\---



\### 5.6 Additional Category Validation



Dosage and Efficacy classification tests were previously performed using separate annotations. Both categories were correctly detected in their respective validation tests.



Metabolism/PK was also detected in a dedicated test, although an additional category was predicted, resulting in a partial validation result.



The PD validation test resulted in Efficacy being predicted instead of PD. This indicates a classification weakness that requires further investigation.



\---



\## 6. Overall Observation



The application demonstrated input handling, rejection of one irrelevant text sample, category-specific threshold behavior, and multi-label classification capability. However, additional systematic testing is required to evaluate generalization, category confusion, negation handling, and classification reliability.



The current validation results are preliminary and are based on a limited number of manually selected test inputs.



\## 7. Experiment 3 – Quantitative Evaluation



The threshold-optimized Experiment 3 model was evaluated using multi-label classification metrics.



| Metric | Score |

|---|---:|

| Subset Accuracy | 93.69% |

| Micro F1-score | 96.14% |

| Macro F1-score | 96.09% |

| Weighted F1-score | 96.14% |



\### 7.1 Metric Interpretation



\- \*\*Subset Accuracy:\*\* Measures the proportion of samples for which the complete predicted label set matches the true label set.

\- \*\*Micro F1-score:\*\* Evaluates overall precision and recall across all label predictions.

\- \*\*Macro F1-score:\*\* Calculates the average F1-score across individual categories, treating each category equally.

\- \*\*Weighted F1-score:\*\* Calculates the category-wise F1 average while accounting for the number of samples in each category.



\### 7.2 Performance Observation



The Experiment 3 model achieved strong overall evaluation scores following category-specific threshold optimization. The macro F1-score indicates that category-wise performance contributes to the overall evaluation, although individual category weaknesses remain.



The PD category requires particular attention because of its limited representation in the dataset and its observed misclassification during manual validation.



\*\*Note:\*\* These scores are preliminary reported evaluation results. Comparisons between experiments should be performed using the same data split and evaluation protocol to ensure a fair assessment.



\## 8. Explainable AI (XAI) Evaluation



\### 8.1 Purpose



The Explainable AI component was integrated to provide feature-level insights into the evidence classification process. It displays text features that contribute to the classification of predicted evidence categories.



\### 8.2 Observed Behavior



During the multi-label validation test, the model predicted Metabolism/PK and Toxicity. The explanation interface displayed relevant features associated with these categories.



For Metabolism/PK, features included terms related to:



\- Metabolism

\- CYP2C19

\- Plasma

\- Concentrations



For Toxicity, features included terms related to:



\- Toxicity

\- Risk

\- Adverse reactions



These features were contextually relevant to the input annotation.



\### 8.3 Interpretation



The feature contribution interface provides insight into which textual features influenced the model's classification scores. It helps users inspect model behavior and makes the classification process more interpretable.



However, feature contributions represent model associations and should not be interpreted as causal relationships, biological mechanisms discovered by the model, or clinical explanations.



\### 8.4 XAI Limitations



\- Feature importance is dependent on the trained model and input text.

\- Important features do not necessarily represent causal biological factors.

\- Explanations may be affected by correlated words and TF-IDF feature representation.

\- The explanation does not replace expert pharmacogenomic interpretation.



\## 9. Limitations



The current model and validation process have several limitations:



1\. The classifier is trained to categorize pharmacogenomic evidence annotations and does not directly predict patient-level drug response or clinical risk.

2\. The validation tests use a limited number of manually selected text samples.

3\. The PD category has limited representation in the dataset, which may affect its classification performance.

4\. The model may struggle with negation, uncertainty, overlapping evidence categories, and context-dependent statements.

5\. TF-IDF represents text using statistical features and does not fully capture semantic relationships.

6\. Feature contributions are model-based explanations and do not establish causal relationships.

7\. The reported evaluation metrics should be interpreted within the dataset and evaluation protocol used.

8\. The model has not been clinically validated and should not be used to make medication or dosage decisions.



\## 10. Future Improvements



Future development may focus on:



\- Increasing the number of examples for underrepresented evidence categories, especially PD.

\- Improving classification performance on ambiguous and overlapping annotations.

\- Developing more systematic negation and uncertainty evaluation.

\- Conducting repeated validation using stratified or group-aware splits.

\- Comparing TF-IDF models with transformer-based language models.

\- Evaluating calibration and category-specific precision and recall.

\- Expanding the Explainable AI interface with clearer and more reliable explanations.

\- Evaluating the model using an independent dataset.



\## 11. Conclusion



The Experiment 3 threshold-optimized classifier was successfully integrated into PharmaGuide AI and evaluated through quantitative metrics and manual functional and robustness tests.



The model demonstrated the ability to classify pharmacogenomic evidence into multiple categories, reject certain unrelated inputs, and provide feature-level insights into its predictions.



The validation also revealed areas requiring further investigation, particularly PD classification, ambiguous evidence, and the limitations of the current feature-based approach.



Overall, the results support the feasibility of a machine learning-based pharmacogenomic evidence classification prototype. Further evaluation and independent validation are required before extending the system toward clinical decision-support applications.







