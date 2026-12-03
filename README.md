# Linear Regression from Scratch with Gradient Descent

Predicting the median monthly basic wage of professional occupations in Singapore from the median age of workers in each occupation. The regression models are fitted with **gradient descent implemented by hand in NumPy**, then checked against the exact least-squares solution.

![Fitted lines](images/fitted_lines.png)

## What's in it

| Model | Equation | Gradient descent | Exact solution | Iterations |
|---|---|---|---|---|
| 1 | ŷ = bx | b = 174.77 | b = 174.80 | 2,670 |
| 2 | ŷ = a + bx | a = 768.69, b = 156.23 | a = 767.56, b = 156.26 | 38 |
| 3 | ŷ = a + bx + cw | a = −2518.74, b = 188.83, c = 254.03 | a = −2520.47, b = 188.87, c = 254.05 | 130,406 |

- A single `gradient_descent()` function fits any number of predictors using the vectorised gradient of the mean squared error.
- Each result is checked against `np.linalg.lstsq`, and all three agree with it to within 0.2%.
- Model 3 is a multiple regression on a random sample of 10 occupations, with a second, randomly generated predictor *w* used to practise fitting three parameters.

## Findings

- Median basic wage rises by roughly **$156 per year of median age** (Model 2).
- Age alone is a weak predictor: the MSE stays around 13.9 million, which means a typical error of about $3,700.
- How fast gradient descent converges depends heavily on feature scale. In Model 3 the error flattens within a few hundred iterations, but the intercept needs over 100,000 steps to settle. Standardising the predictors would fix this.

![Convergence](images/convergence.png)

## Running it

```bash
pip install -r requirements.txt
jupyter notebook linear_regression.ipynb
```

## Data

Ministry of Manpower, Singapore: *Occupational Wages 2021*, median monthly basic wages of professionals, June 2021 (232 occupations). The age-group ranges in the source table are converted to the median age of each group.

## Tools

Python · NumPy · pandas · Matplotlib
