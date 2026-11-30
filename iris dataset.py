# Install libraries (run separately in terminal)
# pip install numpy pandas matplotlib seaborn scipy scikit-learn

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('TkAgg')  

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from scipy.stats import gaussian_kde
from itertools import combinations


# 1. Load Iris Dataset

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df['species'] = pd.Categorical.from_codes(
    iris.target,
    iris.target_names
)

print(df.head())
print(df.info())


# 2. Bar Plot

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x='species'
)

plt.title('Distribution of Iris Species')
plt.xlabel('Species')
plt.ylabel('Number of Samples')

plt.tight_layout()
plt.show()

print(df['species'].value_counts())


# 3. Box Plot

features = [
    'petal length (cm)',
    'sepal width (cm)'
]

for feature in features:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x='species',
        y=feature
    )

    plt.title(f'Box Plot of {feature}')
    plt.xlabel('Species')
    plt.ylabel(feature)

    plt.tight_layout()
    plt.show()


# 4. Histogram

for feature in features:

    plt.figure(figsize=(8, 5))

    for species in iris.target_names:

        data = df[
            df['species'] == species
        ][feature]

        plt.hist(
            data,
            bins=12,
            alpha=0.5,
            label=species
        )

    plt.title(f'Histogram of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')

    plt.legend()
    plt.tight_layout()
    plt.show()


# 5. Quantile Plot

for feature in features:

    plt.figure(figsize=(8, 5))

    for species in iris.target_names:

        data = df[
            df['species'] == species
        ][feature]

        quantiles = np.percentile(
            data,
            np.arange(0, 101)
        )

        plt.plot(
            np.arange(0, 101),
            quantiles,
            label=species
        )

    plt.title(f'Quantile Plot of {feature}')
    plt.xlabel('Percentile')
    plt.ylabel(feature)

    plt.legend()
    plt.tight_layout()
    plt.show()


# 6. Scatter Plots

all_features = iris.feature_names

pairs = list(
    combinations(all_features, 2)
)

for x, y in pairs:

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x=x,
        y=y,
        hue='species',
        style='species',
        s=70
    )

    plt.title(f'{x} vs {y}')

    plt.legend()
    plt.tight_layout()
    plt.show()


# 7. Probability Density Function (PDF)

plt.figure(figsize=(9, 6))

x = np.linspace(
    df['petal length (cm)'].min() - 0.5,
    df['petal length (cm)'].max() + 0.5,
    300
)

for species in iris.target_names:

    data = df[
        df['species'] == species
    ]['petal length (cm)']

    kde = gaussian_kde(data)

    plt.plot(
        x,
        kde(x),
        linewidth=2,
        label=species
    )

plt.title('Probability Density Function of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Probability Density')

plt.legend()
plt.tight_layout()
plt.show()


# 8. Classification Rules

def predict_species(petal_length):

    if petal_length < 2.5:
        return 'Setosa'

    elif petal_length < 4.8:
        return 'Versicolor'

    else:
        return 'Virginica'


# Test Classification

test_values = [1.5, 3.5, 5.5]

for value in test_values:

    prediction = predict_species(value)

    print(
        f'Petal Length: {value} cm --> {prediction}'
    )