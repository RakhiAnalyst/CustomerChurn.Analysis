# CustomerChurn.Analysis

#Project Summary:

An end-to-end data analytics and machine learning project focused on Predict which customers are likely to stop using a service.
Customer retention is significantly more cost-effective than new customer acquisition. This project translates raw customer interaction logs, billing properties, and product demographics into actionable retention frameworks.The pipeline ingests raw structural features, applies custom data scrubbing for structural irregularities (e.g., parsing empty-string values in historical account records), implements multi-class one-hot encoders, scales features using algorithmic distance estimators, and tests predictive models against Accuracy, Recall, and ROC-AUC.

##Key Business Insights

Based on structural Exploratory Data Analysis (EDA) performed on the dataset, the following core churn drivers were identified:Contract Friction: Customers on Month-to-month contracts present an exponentially higher churn rate compared to those on 1 or 2-year commitments. Transitioning month-to-month accounts to longer-term agreements remains the most effective retention play.Financial Tenure Inflection: Customer attrition spikes heavily during the first 1 to 6 months of onboarding. If an account crosses the 24-month threshold, retention stability increases significantly. Early lifecycle intervention is vital.Service Vulnerability: Accounts bundled with Fiber Optic internet infrastructure and lacking premium technical support present high churn rates despite high monthly spend. This suggests potential pricing friction or underlying service delivery issues

#Tech Stack & FrameworksLanguage: 

Python 3.xCore Analytics: pandas, numpyVisualisations: matplotlib, seabornMachine Learning Pipeline: scikit-learnGradient Boosting Engine: xgboost

##Model Performance Baseline

The pipeline tests structural statistical classifiers to balance absolute model reliability against practical recall sensitivity. The experimental baseline yielded the following performance metrics on the test partition:Machine Learning ModelAccuracyRecall (Sensitivity)ROC-AUC ScoreLogistic Regression~80.2%~55.3%~0.844Random Forest~79.6%~50.1%~0.838XGBoost Classifier~78.5%~52.4%~0.825

##Strategic Metric Selection
NoteWhile Accuracy provides a general indicator of model performance, Recall (Sensitivity) serves as the primary metric for this operational deployment. Maximising recall minimises missed churn predictions (False Negatives), ensuring that at-risk users are correctly targeted for proactive retention campaigns.

## Step-by-Step Execution Plan1.
1)Preprocessing and CleaningRe-cast string irregularities inside the TotalCharges metric caused by zero-month tenure entries into numeric variables.Fill tracking voids safely with median valuations to prevent operational downstream skew.
2. Feature ArchitectureMap binary dimensions (e.g., Partner, PaperlessBilling) directly via integer labels.Convert multi-categorical dependencies (e.g., PaymentMethod) into distinct boolean flag maps using one-hot mapping techniques (pd.get_dummies).Scale numerical variables with a StandardScaler to prevent distance-based modeling skew.
3. Training & Validation StrategyPartition data into an 80/20 train-test split using stratified splits to keep target distributions constant.Evaluate predictions against structural evaluation reports and plot multi-model Receiver Operating Characteristic (ROC) vectors.
