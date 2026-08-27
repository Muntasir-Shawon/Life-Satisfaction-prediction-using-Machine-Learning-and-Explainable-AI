# Dataset Dictionary: Life Satisfaction & Well-Being

This dataset provides individual-level socio-economic, health, psychological, environmental, and governance indicators modeled in accordance with international well-being frameworks (OECD Better Life Index, World Happiness Report, and WHO Quality of Life standards).

## Target Variables

| Variable Name | Type | Unit / Range | Description |
| :--- | :--- | :--- | :--- |
| `Life_Satisfaction_Score` | Continuous Float | `1.0` to `10.0` | Primary regression target representing overall subjective well-being on a Cantril ladder scale. |
| `Satisfaction_Level` | Categorical Ordinal | `Low`, `Medium`, `High` | Classification target derived from satisfaction scores (`Low < 6.40`, `Medium 6.40–7.45`, `High > 7.45`). |

---

## Predictive Features

### 1. Demographics & Context
- `Age` (Integer, `18`–`80`): Age of the respondent in years.
- `Gender` (Categorical, `Male`, `Female`, `Non-binary`): Reported gender identity.
- `Education_Level` (Categorical, `High School`, `Vocational`, `Bachelor`, `Master`, `Doctorate`): Highest completed education tier.
- `Urban_Rural` (Categorical, `Urban`, `Suburban`, `Rural`): Residential living environment.

### 2. Economic & Financial
- `Monthly_Income_USD` (Continuous, `$1,200`–`$18,000`): Monthly net household income in USD.
- `Employment_Status` (Categorical, `Employed Full-Time`, `Employed Part-Time`, `Self-Employed`, `Unemployed`, `Retired`): Current employment status.
- `Financial_Stress_Index` (Continuous, `1.0`–`10.0`): Perceived financial difficulty (1 = none, 10 = extreme stress).

### 3. Health & Mental Well-Being
- `Physical_Health_Score` (Continuous, `1.0`–`10.0`): Self-assessed physical health and vitality.
- `Mental_Health_Index` (Continuous, `1.0`–`10.0`): Psychological well-being, mood stability, and resilience.
- `Sleep_Hours_Per_Night` (Continuous, `4.0`–`10.5`): Average hours of restorative sleep per night.
- `Healthcare_Access_Rating` (Continuous, `1.0`–`10.0`): Accessibility and affordability of healthcare services.

### 4. Social & Interpersonal
- `Social_Support_Score` (Continuous, `1.0`–`10.0`): Perceived availability of friends or community to count on in times of trouble.
- `Family_Relationship_Quality` (Continuous, `1.0`–`10.0`): Strength, closeness, and satisfaction with immediate family bonds.
- `Community_Involvement_Score` (Continuous, `1.0`–`10.0`): Engagement in volunteering, neighborhood clubs, or local civic groups.
- `Generosity_Index` (Continuous, `1.0`–`10.0`): Proclivity toward charitable giving and prosocial behavior.

### 5. Work & Daily Life
- `Weekly_Working_Hours` (Continuous, `0`–`75`): Total working hours per week.
- `Work_Life_Balance_Score` (Continuous, `1.0`–`10.0`): Satisfaction with equilibrium between professional and personal life.
- `Job_Satisfaction_Score` (Continuous, `1.0`–`10.0`): Self-rated career and daily job fulfillment.
- `Commute_Time_Minutes` (Continuous, `0`–`120`): Daily one-way commute duration in minutes.

### 6. Freedom, Governance & Environment
- `Freedom_Life_Choices` (Continuous, `1.0`–`10.0`): Perceived freedom to make significant life decisions autonomously.
- `Perception_of_Corruption` (Continuous, `1.0`–`10.0`): Perceived corruption across public administration and business (higher = more corruption).
- `Trust_in_Institutions` (Continuous, `1.0`–`10.0`): Confidence in legal, civic, and governmental systems.
- `Safety_Security_Index` (Continuous, `1.0`–`10.0`): Feeling of personal safety walking alone and living in neighborhood.
- `Environmental_Quality_Score` (Continuous, `1.0`–`10.0`): Access to green spaces, clean water, and general environmental quality.
- `Air_Quality_Index` (Continuous, `10`–`150`): Ambient AQI score (lower = cleaner air).
