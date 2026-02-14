import pandas as pd
import matplotlib.pyplot as plt

#reading the file, with a focus on the column ViolentCrimesPerPop
dataFrame_crime_csv = pd.read_csv("crime1.csv")
dataFrameColumn_ViolentCrimesPerPop = dataFrame_crime_csv["ViolentCrimesPerPop"]

#histogram for the data
plt.hist(dataFrameColumn_ViolentCrimesPerPop, bins=20)
plt.title("Violent Crimes per Population Histogram")
plt.xlabel("Violent Crimes")
plt.ylabel("Frequency")
plt.show()

#boxplot for the data
plt.boxplot(dataFrameColumn_ViolentCrimesPerPop)
plt.title("Violent Crimes per Population Boxplot")
plt.ylabel("Violent Crimes")
plt.xlabel("Population")
plt.show()

#Q&A
#Q1: The histogram shows how values are spread across different ranges.In the histogram most of the values are concentrated in the lower range signifying the data isn't evenly distributed.
#Q2: The box plot shows the median as the red line inside the box.
#Q3: The points that aren't in the whiskers is what signifies the presence of outliers.