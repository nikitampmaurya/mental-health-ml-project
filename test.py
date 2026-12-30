import sys # built-in module, used to access system-specific information e.g. sys.version (Python version), sys.platform (identify operating system) and sys.path (to see where Python searches for modules)
import pandas as pd # library used for data manipulation and analysis, work with structured data such as DataFrames and Series, to read CSV and Excel files
from pathlib import Path # pathlib is module used to work with file and directory paths, Path is a class imported from pathlib, makes handling file paths easier and more readable across different operating systems
import numpy as np # library to work with array and matrix
import matplotlib.pyplot as plt # Matplotlib is library used for data visualisation, pyplot is module within Matplotlib that provides functions to create graphs, such as line plots, bar charts and scatter plots
import seaborn as sns # Seaborn is Python data visualisation library built on top of Matplotlib, provides high-level functions to create attractive statistical visualisations, such as heatmaps, box plots, histograms and distribution plots
import sklearn # is the import name for Scikit-learn, Python machine learning library. It provides tools for building, training, evaluating and validating machine learning models, supports classification, regression, clustering and preprocessing
from sklearn.model_selection import train_test_split # importing sklearn does not automatically import every function inside its submodules.
from matplotlib.ticker import PercentFormatter # PercentFormatter is class from Matplotlib's ticker module. It formats axis values as percentages, making graphs easier to interpret when displaying proportions or percentage values."


module_versions = False # to note down version of each module, after checking the versions, set it false to avoid cluttering the terminal
if module_versions:
    print("Python version:", sys.version)
    print("Pandas:", pd.__version__)
    print("NumPy:", np.__version__)
    print("Matplotlib,pyplot:", plt.matplotlib.__version__)
    print("Seaborn:", sns.__version__)
    print("Scikit-learn:", sklearn.__version__)

# Read in data
csv_path = Path(__file__).parent / "survey_data.csv" # __file__ represents location of current Python script, Path() converts it into a Path object, .parent retrieves its containing directory, and / joins that directory with the CSV filename, this helps locate files without hardcoding full file paths.
df = pd.read_csv(csv_path) # reading CSV file into a pandas DataFrame
pd.set_option('display.max_columns', None) # to view all the columns

show_data_info = False # after checking all info, set it to false to avoid cluttering the console
if show_data_info:
    print(df.head(),'\n') # view first few rows
    print("No of rows and columns: ",df.shape, '\n') # 1259 rows and 27 columns
    print(df.info(), '\n') # only age is the numeric column, others are str
    print(df.isnull().sum(), '\n') # state, self_employed, work_interfere and comments columns have null values
    # we will ignore the following columns: comments and timestamp (when they filled in the survey) because they are not useful

    df.columns = df.columns.str.lower() # converting all the column names into lowercase for easier handling

    print(df['country'].value_counts()) # majorly US while other country contribute by one or two entries. 
    # therefore we will drop country and state

    df = df.drop(['timestamp','country','state','comments'], axis = 1) # removing irrelevant columns

    columns_list = list(df.columns) # list of columns

    for each_column in columns_list:
        print(each_column, df[each_column].unique(), '\n') # print unique values of each column

        # age has very low and high values, we address this shortly
        # gender has many 59 categories, we will have to simply it
        # self_employed has nan values which we will have to remove apart from yes and no.
        # family_history, treatment, remote_work, tech_company columns are alright with only two values (yes or no)
        # work_interfere also has nan values and ordinal categories (['Often', 'Rarely', 'Never', 'Sometimes', nan])
        # no_employees is also ordinal categories (has numeric range) (['6-25', 'More than 1000', '26-100', '100-500', '1-5', '500-1000'])
        # benefits, care_options, wellness_program, seek_help, anonymity,mental_vs_physcial are alright with three options yes, no, dont know/not sure
        # leave has ordinal categories (['Somewhat easy','Don't know','Somewhat difficult', 'Very difficult','Very easy'])
        # mental_health_consequence, phys_health_consequence, has three values only (['No', 'Maybe', 'Yes'])
        # coworkers and supervisor has three values (['Yes', 'No', 'Some of them'])
        # mental_health_interview, phys_health_interview has three values (['Maybe', 'No', 'Yes'])
        # obs_consequences is fine with two values yes or no

else: # when show_data_info is false, all the if statements will be skipped and only the else statements will run
    df.columns = df.columns.str.lower() # to keep column names lowercase for easier handling
    df = df.drop(['timestamp','country','state','comments'], axis = 1) # to drop irrelevant columns


#### Data Cleaning ####
# after checking the above results, we need to clean two columns

# 1. Age - values too extreme some are either very young or very old

if show_data_info:
    # First checking for NA value
    print("No of na values: ",df["age"].isna().sum(), "\n") # not found

    df_sorted = df.sort_values(by='age', ascending = True) # sorting to understand highest and lowest values
    print("Young Age: ",df_sorted["age"].head(10),"\n") # top 10 lowest values of age
    print("Old Age: ",df_sorted["age"].tail(10),"\n") # top 10 highest value of age

    plt.figure() # create blank plot
    plt.hist(df['age'], bins = 10, edgecolor = "black") # draw histogram by dividing age into 10 intervals
    plt.title('Age (Before Cleaning)') # one bin because because the maximum value is 999999, Matplotlib creates very wide bins. 
    # Most normal ages get grouped into the first bin, making the histogram look as though there is only one peak near zero.

df = df[(df["age"] >= 18) & (df["age"] <= 68)] # keeping only adults and senior candidates only uptil 68.

if show_data_info: 
    
    plt.figure() 
    plt.hist(df['age'], bins=10, edgecolor='black')
    plt.title('Ages (After cleaning') # majority of the candidates are between 20 and 50 of age.

    # Show plots
    plt.show()

# 2. Gender - We have 46 different categories of genders that we need to simplify

if show_data_info:
    print("Total types of genders (Before cleaning): ", df["gender"].nunique()) # we have 46 genders
    # they are as follows:
    # ['Female', 'M', 'Male','male','female','m', 'Male-ish', 'maile', 'Trans-female', 'Cis Female', 'F', 'something kinda male?', 'Cis Male',
    # 'Woman', 'f', 'Mal', 'Male (CIS)', 'queer/she/they', 'non-binary', 'Femake', 'woman', 'Make', 'Nah', 'Enby', 'fluid', 'Genderqueer', 'Female ',
    # 'Androgyne', 'Agender', 'cis-female/femme', 'Guy (-ish) ^_^', 'male leaning androgynous','Male ', 'Man', 'Trans woman', 'msle', 'Neuter',
    # 'Female (trans)', 'queer', 'Female (cis)', 'Mail', 'cis male', 'Malr', 'femail','Cis Man', 'ostensibly male, unsure what that really means']

# cleaning gender column 
df['gender'] = df['gender'].replace(['Female', 'female', 'Cis Female', 'F', 'Woman', 'f', 'Femake', 'woman', 'cis-female/femme', 'femail', 'Female (cis)', 'Female '], 'Female') 
df['gender'] = df['gender'].replace(['M', 'Male', 'male', 'm', 'Male-ish', 'maile', 'Cis Male', 'Mal', 'Male (CIS)', 'Make', 'Cis Man', 'Malr', 'cis male', 'Mail',  'msle', 'Man' ,  'Male '], 'Male') 
df['gender'] = df['gender'].replace(['Trans-female','something kinda male?', 'queer/she/they','non-binary',  'Nah','Enby','fluid','Genderqueer',  'Androgyne', 'Agender',  'queer', 'Female (trans)',  'Neuter', 'Trans woman', 'male leaning androgynous', 'Guy (-ish) ^_^' , 'ostensibly male, unsure what that really means'], 'Others')


if show_data_info:
    print("total types of genders (After Cleaning): ", df["gender"].nunique()) # now only three types
    print(df['gender'].value_counts()) # majorly men (986) followed by female (246) and then others (18), very high imbalance between genders we cannot say men more prone
                                         

#### Exploratory Data Analysis ####

Run_EDA = True # to run code under if statement and we can switch this off by changing it to False

# let us split data into 80% train and 20% test. So we dont perform EDA on test since it leads to data leakage/studying for exam by using actual exam paper (cheating on exam)
train, test = train_test_split(df, test_size = 0.2, stratify = df['treatment'], random_state=1) # random_state is used to make your random train-test split reproducible

colour_palette = {"Yes":"#0072B2","No":"#D55E00"} # setting colour for treatment columns

if Run_EDA:
    print('Dimensions of Train Dataset: ', train.shape) # 1000 rows and 23 columns
    print('Diminsions of Test Dataset: ', test.shape) # 250 rows and 23 columns

    # 1. Treatment column : starting with our target variable:

    sns.set_style("white") # setting the background of plot 
    plt.figure(figsize=(10, 8)) # setting dimensions of plot
    treatment_proportion = round(train['treatment'].value_counts(normalize = True).reset_index(name = 'percentage'),3) # count total no of yes and no within treatment column and turn it into proportions, then put into dataframe with two columns (treatment, percentage)
    ax = sns.barplot(x = 'treatment', y = 'percentage', data = treatment_proportion,  hue='treatment', palette = colour_palette) # create bar plot with these columns and colour

    for bar in ax.patches: # for each bar 
        width = bar.get_width() # get width to place label
        height = bar.get_height() # get height to place label
        x,y = bar.get_xy() # get x and y or-ordinate on left hand side bottom
        ax.annotate(f'{height:.1%}', (x + bar.get_width() / 2,height + 0.005), fontsize=16) # turn proportion into percent, place in the calculated center


    ax.set_xlabel("Sought treatment", fontsize = 16) # rename the x axis label
    ax.set_ylabel("Percentage", fontsize = 16) # rename the y axis label
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Yes', 'No'], fontsize=16, fontweight='bold') # make yes and no bold
    ax.tick_params(axis='y', labelsize=16) # make tick bold
    ax.yaxis.set_major_formatter(PercentFormatter(1)) # turn proportions into percent
    plt.title('What proportion of participants sought mental health treatment?', fontsize = 16, fontweight = "bold") # make title bold 
    plt.show() # to show the plot

    # My observations: 
    # # Result: Nearly equal proportions of people sought (50.5%) and did not seek treatment (49.5%).
    # Both classes are well represented, so resampling is not required to address class imbalance.
    # When evaluating the model, consider recall to minimise false negatives.


    # 2. Age Column

    sns.set_style("white") # setting the background of plot 
    plt.figure(figsize=(10, 8)) # setting dimensions of plot
    ax = sns.histplot(x="age", data = train, bins = 20, hue="treatment", palette=colour_palette) # create histogram to view distributions with these columns and colour

    ax.set_xlabel("Age (in years)", fontsize = 16) # rename the x axis label
    plt.title("Does age differ between people who sought treatment and those who did not?", fontsize = 16, fontweight="bold") # set title, its font style and size
    plt.show()
    # distribution between two group is very overlapping, may not alone stand as strong predictor

    # 3. Gender 
    
    # there are two graphs for each variable, the second graph is more informative and useful for this project because
    #  the number of participants varies across each column/variable
    # calculating percentages within each group accounts for differences in group sizes 
    # and allows a fairer comparison of treatment-seeking behaviour within each column/variable

    # make two DF 
    # first one with with gender,treatment, count and percentage across all gender
    gender_treatment_percentage = train.groupby(['gender', 'treatment']).size().reset_index(name='count')
    gender_treatment_percentage['percentage'] = (gender_treatment_percentage['count']/ gender_treatment_percentage['count'].sum())*100
    # for calculating the percentage of treatment status within each gender
    gender_treatment_percentage['percentage within each gender'] = (gender_treatment_percentage['count'] / gender_treatment_percentage.groupby('gender')['count'].transform('sum'))*100
    print(gender_treatment_percentage)
    
    # to observe treatment status acrosss all genders
    sns.set_style("white")
    ax = sns.barplot(x='gender', y = 'percentage', data = gender_treatment_percentage, hue='treatment', palette=colour_palette)

    for p in ax.patches: 
        width = p.get_width()
        height = p.get_height()
        if height > 0:
            x,y = p.get_xy()
            ax.annotate(f'{height:.1f}%', (x + p.get_width() / 2, height +0.6), ha='center', fontweight='bold')

    ax.set_xlabel("Gender of participants", fontsize=16)
    ax.set_ylabel("Percentage of study group", fontsize=16)
    plt.title('What proportion of each gender sought or did not seek treatment across all groups?', fontsize=16, fontweight='bold')
    plt.show() # major imbalance across genders, most of the participants are male and mostly chose not to seek treatment but this does not mean men are less likely to seek treatment and others has very few count less than 15 participants.  
    # small sample sizes make percentages less reliable and more sensitive to individual responses

    # to compares treatment-seeking percentages within each gender 
    sns.set_style("white")
    ax = sns.barplot(x='gender', y = 'percentage within each gender', data = gender_treatment_percentage, hue='treatment', palette=colour_palette)
    
    for p in ax.patches: 
        width = p.get_width()
        height = p.get_height()
        if height > 0:
            x,y = p.get_xy()
            ax.annotate(f'{height:.1f}%', (x + p.get_width() / 2, height +0.6), ha='center', fontweight='bold')
    
    ax.set_xlabel("Gender of participants", fontsize=16)
    ax.set_ylabel("Percentage within each group", fontsize=16)
    plt.title('What proportion of each gender sought or did not seek treatment within each group?', fontsize=16, fontweight='bold')
    plt.show() # higher proportion of female and other-gender participants reported seeking mental health treatment, whereas
    # a higher proportion of male participants reported not seeking treatment
    # however others group has fewer than 15 participants, making percentage of that group more sensitive to individual responses


    # 4. Self-employed
     
    # make two DF 
    # first with self-employed, treatment, count and percentage across all group
    self_employed_treatment_percentage = train.groupby(['self_employed', 'treatment']).size().reset_index(name='count') 
    # automatically excludes those 18 missing values because groupby() uses dropna=True by default
    self_employed_treatment_percentage['percentage'] = (self_employed_treatment_percentage['count']/self_employed_treatment_percentage['count'].sum())*100 
    # second with self-employed, treatment, count and percentage within each group
    self_employed_treatment_percentage['percentage within each group'] = (self_employed_treatment_percentage['count']/self_employed_treatment_percentage.groupby('self_employed')['count'].transform('sum')) * 100
    print(self_employed_treatment_percentage)
    
    # to explore treatment-seeking percentage across all groups
    sns.set_style('white')
    ax = sns.barplot(x='self_employed', y='percentage', data =self_employed_treatment_percentage, hue = 'treatment', palette=colour_palette)

    for p in ax.patches:
        width = p.get_width()
        height = p.get_height()
        if height > 0:
            x,y = p.get_xy()
            ax.annotate(f'{height:.1f}%', (x + p.get_width() / 2, height +0.6), ha='center', fontweight='bold')
    
    ax.set_xlabel("Status of being self-employed", fontsize=16)
    ax.set_ylabel("Percentage of each group", fontsize=16)
    plt.title('What proportion of self-employed and non-self-employed participants sought or did not seek treatment across all groups', fontsize=16, fontweight='bold')
    plt.show() # there is major imbalance between two groups, majority of the participants are not self-employed, moreover, similar distribution within each group. Not useful for training model

    # to explore treatment-seeking within each sub-group

    sns.set_style('white')
    ax = sns.barplot(x='self_employed',y='percentage within each group', data =self_employed_treatment_percentage, hue = 'treatment', palette=colour_palette)

    for p in ax.patches:
        width = p.get_width()
        height = p.get_height()
        if height > 0:
            x,y = p.get_xy()
            ax.annotate(f'{height:.1f}%', (x + p.get_width() / 2, height +0.6), ha='center', fontweight='bold')
            
    ax.set_xlabel("Status of being self-employed", fontsize=16)
    ax.set_ylabel("Percentage within each group", fontsize=16)
    plt.title('What proportion of self-employed and non-self-employed participants sought treatment?', fontsize=16, fontweight='bold')
    plt.show() # Self-employed participants showed a slightly higher proportion of treatment-seeking (Yes), whereas non-self-employed participants showed a slightly higher proportion of not seeking treatment (No).
    # hence not useful due to minimal difference


    # 5. Family history
    # make two DF
    # one with family-history, treatment, count and percentage across groups
    family_history_treatment_percentage = train.groupby(['family_history','treatment']).size().reset_index(name='count')
    family_history_treatment_percentage['percentage'] = (family_history_treatment_percentage['count']/family_history_treatment_percentage['count'].sum())*100
    # second with family-history, treatment, count and percentage within each group
    family_history_treatment_percentage['percentage within each group'] = (family_history_treatment_percentage['count']/family_history_treatment_percentage.groupby('family_history')['count'].transform('sum')) * 100
    print(family_history_treatment_percentage)
    
    # to explore treatment seeking percentage across all groups
    sns.set_style('white')
    ax = sns.barplot(x='family_history', y = 'percentage',data=family_history_treatment_percentage, hue='treatment', palette=colour_palette)

    for p in ax.patches:
        width = p.get_width()
        height = p.get_height()
        if height > 0:
            x, y = p.get_xy()
            ax.annotate(f'{height:.1f}%', (x + p.get_width() / 2, height + 0.7), ha='center', fontweight='bold')

    # Plot settings
    ax.set_xlabel("Family History", fontsize=16)
    ax.set_ylabel("Percentage of study group", fontsize=16)
    plt.title('What proportion of participants with and without a family history sought or did not seek treatment across all groups?', fontsize=14, fontweight='bold')
    plt.show() # Participants with family history tend to seek treatment more than participants with no family history

    # to explore treatment seeking percentage within each group
    sns.set_style('white')
    ax = sns.barplot(x='family_history', y = 'percentage within each group',data=family_history_treatment_percentage, hue='treatment', palette=colour_palette)
    
    for p in ax.patches:
        width = p.get_width()
        height = p.get_height()
        if height > 0:
            x, y = p.get_xy()
            ax.annotate(f'{height:.1f}%', (x + p.get_width() / 2, height + 0.7), ha='center', fontweight='bold')
    
    # Plot settings
    ax.set_xlabel("Family History", fontsize=16)
    ax.set_ylabel("Percentage within each group", fontsize=16)
    plt.title('What proportion of participants with and without a family history sought or did not seek treatment within each group?', fontsize=14, fontweight='bold')
    plt.show() # similar observation 


