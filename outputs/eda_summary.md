# Titanic Exploratory Data Analysis Report

- **Training Set**: `891` passengers, `12` columns; survival rate **`38.38%`** (`342` survived, `549` perished).
- **Test Set**: `418` passengers, `11` columns (`PassengerId` `892` to `1309`, zero overlap with train).
- **Missingness Signals**: `Cabin` missing in `77.1%` of train (`78.2%` test) — not random, strongly tied to lower ticket classes; `Age` missing in `19.9%` of train (`20.6%` test); `Embarked` missing in `2` train rows; `Fare` missing in `1` test row (`PassengerId 1044`, 3rd class).
- **Key Survival Drivers**:
  - `Sex`: Female survival `74.2%` vs Male `18.9%`.
  - `Sex x Pclass`: 1st-class females `96.8%` vs 3rd-class females `50.0%`; 1st-class males `36.9%` vs 3rd-class males `13.5%`.
  - `Title` from `Name`: Distinguishes young boys (`Master`) from adult men (`Mr`) even when `Age` is missing, and normalizes rare titles (`Dona` in test -> `Noble`).
  - `Ticket` & `Fare`: Shared tickets carry total party fare, so dividing `Fare / TicketGroupSize` yields true per-person ticket wealth.
  - `FamilySize`: Non-linear U/inverted-U curve — small families (2-4) survived best, while solo travelers and huge families (5+) fared poorly.