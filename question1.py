import pandas as pd
import numpy as np

#reading the file, with a focus on the column ViolentCrimesPerPop
crimeDataFrame = pd.read_csv("crime1.csv")
violentCrimesColumn = crimeDataFrame["ViolentCrimesPerPop"]

#finding mean, median, standard deviation, max and min values using numpy
meanViolentCrimesPerPop = np.mean(violentCrimesColumn)
medianViolentCrimesPerPop = np.median(violentCrimesColumn)
stdViolentCrimesPerPop = np.std(violentCrimesColumn)
minValViolentCrimesPerPop = np.min(violentCrimesColumn)
maxValViolentCrimesPerPop = np.max(violentCrimesColumn)

#printing all measures
print(f"The statistical measures of this column are the following:\n Mean = {meanViolentCrimesPerPop}\n Median = {medianViolentCrimesPerPop}\n"
      f" Standard deviation = {stdViolentCrimesPerPop}\n Minimum value = {minValViolentCrimesPerPop}\n Maximum value = {maxValViolentCrimesPerPop}")

#Q&A answers
#Q1: The mean being higher than the median suggests a right-skewed distribution. This is because the higher outliers skew the distribution towards the right.
#Q2: Extreme values affect the mean more because it uses all values to find the average while the median is just the middle most value so it tends to not shift highly unless there are a lot of smaller or larger outliers which change the middle position of the data.