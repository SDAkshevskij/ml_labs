import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from from_scratch.linear_regression import LinearRegression
from from_scratch.scalers import StandardScaler


class Preprocessor(TransformerMixin, BaseEstimator):
    """Build the 21 scorecard and branch features for RiskScore regression."""

    THRESHOLDS = {
        "CreditScore": (600, 650, 700, 750),
        "DebtToIncomeRatio": (0.2, 0.3, 0.4, 0.5),
        "CreditCardUtilizationRate": (0.2, 0.4, 0.6),
        "LengthOfCreditHistory": (3, 7, 10),
        "AnnualIncome": (30_000, 50_000, 80_000, 120_000),
        "NetWorth": (50_000, 100_000, 250_000, 500_000),
    }
    EDUCATION = {"High School": 0, "Associate": 1, "Bachelor": 2, "Master": 3, "Doctorate": 4}
    CATEGORIES = {
        "MaritalStatus": ("Single", "Divorced", "Widowed"),
        "HomeOwnershipStatus": ("Rent", "Own", "Other"),
        "LoanPurpose": ("Debt Consolidation", "Auto", "Education", "Other"),
        "EmploymentStatus": ("Self-Employed", "Unemployed"),
    }

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("Preprocessor.fit requires the RiskScore target")
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(X) != len(target):
            raise ValueError("X and y must have the same number of rows")

        frame = X.drop(columns=["RiskScore", "ID"], errors="ignore")
        numeric = frame.select_dtypes(include="number")
        categorical = frame.select_dtypes(exclude="number")
        self.input_columns_ = list(frame.columns)
        self.fill_values_ = pd.concat([numeric.median(), categorical.mode().iloc[0]])
        self.education_code_ = self.EDUCATION[self.fill_values_["EducationLevel"]]
        frame = self._filled(frame)

        cutoff = np.interp(frame["CreditScore"], [300, 600, 850], [57, 57, 41])
        upper = self._refine_branches(self._scores(frame, binary=True), target, target > cutoff)

        self.branch_scaler_ = StandardScaler()
        inputs = self.branch_scaler_.fit_transform(self._branch_inputs(frame))
        zone = np.ones(len(target), dtype=bool)
        for _ in range(6):
            self.branch_model_ = LinearRegression().fit(inputs[zone], upper[zone].astype(float))
            index = self.branch_model_.predict(inputs)
            next_zone = (index > 0) & (index < 1)
            if np.unique(upper[next_zone]).size < 2:
                break
            zone = next_zone
        return self

    def transform(self, X):
        check_is_fitted(self, ["branch_scaler_", "branch_model_"])
        frame = self._filled(X)
        scores = self._scores(frame)
        inputs = self.branch_scaler_.transform(self._branch_inputs(frame))
        index = self.branch_model_.predict(inputs)
        probability = pd.DataFrame({
            "branch_p": np.clip(index, 0, 1),
            "branch_p_soft": np.clip((index - 0.5) * 0.7 + 0.5, 0, 1),
            "branch_p_steep": np.clip((index - 0.5) * 1.4 + 0.5, 0, 1),
        }, index=frame.index)
        interactions = scores.mul(probability["branch_p"], axis=0).add_suffix("_x_branch_p")
        return pd.concat([scores, probability, interactions], axis=1)

    def _filled(self, X):
        return X.loc[:, self.input_columns_].fillna(self.fill_values_)

    def _scores(self, frame, binary=False):
        data = {}
        for column, thresholds in self.THRESHOLDS.items():
            passed = frame[column].to_numpy()[:, None] >= thresholds
            if binary:
                data.update({
                    f"{column}>={threshold}": passed[:, i].astype(float)
                    for i, threshold in enumerate(thresholds)
                })
            else:
                data[f"{column}_score"] = passed.sum(axis=1).astype(float)
        data["Bankruptcy"] = frame["BankruptcyHistory"].astype(float)
        data["PreviousDefaults"] = frame["PreviousLoanDefaults"].astype(float)
        data["NotEmployed"] = frame["EmploymentStatus"].ne("Employed").astype(float)
        return pd.DataFrame(data, index=frame.index)

    def _branch_inputs(self, frame):
        excluded = ["ApplicationDate", "AnnualIncome", "BaseInterestRate",
                    "EducationLevel", *self.CATEGORIES]
        inputs = frame.drop(columns=excluded).astype(float)
        inputs["AgeSquared"] = frame["Age"].astype(float).pow(2)
        inputs["Month"] = pd.to_datetime(frame["ApplicationDate"]).dt.month.astype(float)
        inputs["Education"] = frame["EducationLevel"].map(self.EDUCATION).fillna(self.education_code_)
        for column, levels in self.CATEGORIES.items():
            for level in levels:
                inputs[f"{column}={level}"] = frame[column].eq(level).astype(float)
        return inputs

    @staticmethod
    def _refine_branches(steps, target, upper):
        if np.unique(upper).size < 2:
            raise ValueError("The training target must contain both RiskScore branches")
        steps = steps.to_numpy()
        for _ in range(50):
            high = LinearRegression().fit(steps[upper], target[upper])
            low = LinearRegression().fit(steps[~upper], target[~upper])
            high_error = np.abs(target - high.predict(steps))
            low_error = np.abs(target - low.predict(steps))
            refined = high_error < low_error
            if np.array_equal(refined, upper) or np.unique(refined).size < 2:
                break
            upper = refined
        return upper
