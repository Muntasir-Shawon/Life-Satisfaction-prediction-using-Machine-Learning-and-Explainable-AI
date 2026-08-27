# Dataset Dictionary: Real-World World Happiness & Life Satisfaction Dataset

**Source:** [Kaggle: World Happiness Report (UN SDSN)](https://www.kaggle.com/datasets/unsdsn/world-happiness) & [Kaggle: World Happiness Panel](https://www.kaggle.com/datasets/mathurinache/world-happiness-report) / [Gallup World Poll](https://www.gallup.com/analytics/318875/global-happiness-center.aspx) / [United Nations Sustainable Development Solutions Network (SDSN)](https://worldhappiness.report/).

This real-world dataset captures global subjective well-being across **166 countries** spanning **2005 to 2020** ($N=1,949$ country-year observations).

---

## 🎯 Target Variables

| Variable Name | Type | Domain / Range | Description |
| :--- | :--- | :--- | :--- |
| `Life_Satisfaction_Score` | Continuous Float | `2.375` – `8.019` | The **Cantril Life Ladder** score. Respondents rate their current life from `0` (worst possible life) to `10` (best possible life). |
| `Satisfaction_Level` | Categorical Ordinal | `Low`, `Medium`, `High` | Standard tier categorization: `Low (< 4.80)`, `Medium (4.80 – 6.20)`, `High (> 6.20)`. |

---

## 📊 Predictive Features

### 1. Geographic & Temporal Identifiers
- `Country_Name` (String): Name of the nation (166 sovereign countries).
- `Regional_Indicator` (Categorical): Global geographic and socio-cultural region (*Western Europe*, *North America and ANZ*, *Latin America and Caribbean*, *Central and Eastern Europe*, *East Asia*, *Southeast Asia*, *South Asia*, *Middle East and North Africa*, *Sub-Saharan Africa*, *Commonwealth of Independent States*).
- `Year` (Integer, `2005` – `2020`): Survey reporting year.

### 2. Economic & Material Prosperity
- `Log_GDP_per_Capita` (Continuous, `6.63` – `11.65`): Natural log of Gross Domestic Product per capita at Purchasing Power Parity (PPP in constant 2017 international dollars), sourced from the World Development Indicators (World Bank).

### 3. Social Support & Community
- `Social_Support` (Continuous, `0.29` – `0.99`): National average of binary responses ($0$ or $1$) to the Gallup question: *"If you were in trouble, do you have relatives or friends you can count on to help you whenever you need them?"*

### 4. Health & Longevity
- `Healthy_Life_Expectancy` (Continuous, `32.3` – `77.1` years): Healthy Life Expectancy at birth (HALE), extracted from World Health Organization (WHO) Global Health Observatory data repositories.

### 5. Freedom & Governance
- `Freedom_Life_Choices` (Continuous, `0.26` – `0.99`): National average of responses to: *"Are you satisfied or dissatisfied with your freedom to choose what you do with your life?"*
- `Perceptions_of_Corruption` (Continuous, `0.035` – `0.983`): The average of binary answers to two Gallup questions measuring corruption in government and in business.
- `Generosity` (Continuous, `-0.33` – `0.70`): The residual of regressing national average responses to the question: *"Have you donated money to a charity in the past month?"* on GDP per capita.

### 6. Emotional Affect
- `Positive_Affect` (Continuous, `0.32` – `0.94`): Average frequency of positive emotional states (happiness, laughter, enjoyment) experienced during the previous day.
- `Negative_Affect` (Continuous, `0.08` – `0.70`): Average frequency of negative emotional states (worry, sadness, anger) experienced during the previous day.
