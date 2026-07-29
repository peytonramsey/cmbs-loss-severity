# Machine Learning Analyst Technical Assignment

**Instructions:** This task is akin to the kind of analysis and problem solving that the team performs. The problem has two parts, where the first part is focused on data exploration and the second is focused on modeling. Both parts of the problem are partially open-ended and you are asked to draw conclusions from a sample of provided real-world data.

Solutions will only be reviewed if the following 4 files are returned:

- `part1.txt` or `part1.docx`: A written response to Part 1.
- `part1.ipynb`: Jupyter notebook that contains code, graphs, and other outputs for Part 1.
- `part2.txt` or `part2.docx`: A written response to Part 2.
- `part2.py` or `part2.ipynb`: A python or Jupyter notebook that contains code, graphs, and other outputs for Part 2.

You may use any online and physical resources, documentation, texts, notes, etc. to work on this problem, with the exception of asking others to complete the work on your behalf, which is prohibited.
Please ensure your code is readable and runs correctly, but documentation of any specific kind is not required.

**Problem Statement:**

When financing the purchase of a commercial property, such as an office building or shopping center, a borrower typically takes out a 10-year loan. These loans are often packaged into bonds, which can be traded on the market. The performance of these bonds is closely tied to the repayment of the underlying loans and therefore to the financial success of the operation of the property. If a property's rental income falls below expectations, the borrower might struggle to make timely loan payments and eventually default on the loan.

As with most asset-backed loans, if the borrower defaults, the lender may repossess the property and sell it to recover losses. However, the sale price can sometimes be lower than the outstanding loan balance. For example, if a borrower owes $200 million but the property's value has dropped to $150 million, the lender faces a $50 million shortfall. This loss amount is referred to as severity.

This is a well-known risk in trading commercial mortgage-backed securities. Since the losses on the loans can translate to investment losses on the corresponding bonds, it is important to be able to assess these risks when making trading decisions.

**Data:** You will find three attached csv files, with the following columns:

*property_data.csv:* This file contains property-level attributes

- `propname`: property identifier
- `cssaproptype`: shorthand notation for property type
- `proptype`: longhand property type
- `proptypelong`: detailed property type
- `state`: US state of the building
- `msa_category`: location of building grouped by metropolitan statistical area (MSA)
- `year_built`: year building was constructed
- `sqft`: size of building in sqft

*loan_data.csv:* This file contains information about the loan and property related information collected by the loan originators. Note that one property can be split across multiple loans.

- `loan_id`: loan identifier
- `propname`: property identifier
- `orig_date`: date the loan originated or began
- `end_date`: end date of loan
- `loan_size_mm`: size of loan in millions of dollars
- `occ_at_orig`: occupancy rate, or fraction of leasable square footage that was leased, when the loan was originated
- `occ`: most recently updated occupancy rate
- `ltv`: loan-to-value ratio, or the amount of the loan divided by the market value of the building
- `noi_at_orig`: income of the property (e.g. from leases) when loan was originated
- `noi`: most recently updated income
- `is_30d`: 1 if loan is 30 days delinquent (i.e. missed a mortgage payment)
- `is_90d`:  1 if loan is 90 days delinquent (i.e. missed several mortgage payments)
- `severity`: the severity of the loan as a percent value (between zero and one)

*predictions.csv:* This file contains 1,000 loans with the same feature set as loan_data.csv. There is also information about these properties in property_data.csv. You will notice that the severity column is empty.

**Part 1: Offices are in Distress?**

In recent years, office buildings have been thought to be faring worse than other types of commercial property because of increased remote and hybrid/flexible working patterns, which reduce firms’ demand for office space.  A portfolio manager comes to you with the hypothesis that this is reflected in office buildings having higher severities, since lower demand for office space results in a combination of higher vacancies and lower rents, both of which weigh negatively on the performance of a bond.

There are essentially two types of commercial buildings that contain offices: 

1.	single-purpose office buildings, and 

2.	mixed unit properties, where a proportion of the property is office space.

Properties of type (2) include buildings like the Prudential Center, which contains both offices and a retail shopping center.

There are also mixed unit properties which contain no offices, for example a building that has an apartment building on top of a hotel. Finally, there are single-purpose non-office properties, like a warehouse or a shopping mall.

In order to assess the portfolio manager’s hypothesis:

1.	Read in the two data files and merge them appropriately
2.	Compute the average severities for office, mixed-unit with office, and non-office
3.	Create one plot, table, or graph that illustrates these results
4.	Briefly answer:
    a.	Do you agree with the portfolio manager’s hypothesis that offices appear more distressed?
    b.	What might explain your findings?

Include your data analysis in your python script/notebook, including the code to generate any specific numbers or figures you reference. The written response to these questions should be included in part1.txt/.docx and reference your code outputs.

**Part 2: Modeling Loss**

The portfolio manager asks you to go a step further and try to predict severity. A natural model to begin with is simple linear regression. Unfortunately, we’ll see that a linear regression may not be the appropriate model to address this question.

Using the data, set up and run a linear regression, using a subset of the features you consider reasonable, to predict the severity values. Take notice that some of the features, such as property type, are not numeric by default and others may have missing or unreasonable values.

For each feature you include, write one sentence explaining your reasoning for why it should be included. If you also decide to construct new features from the data, create interaction terms, categorify existing features, or fill missing values, these choices should also be explained.

The code for your linear regression should print the r^2 value and the mean squared error of the regression-predicted severity versus the true severity. It should also produce a scatter plot where the x-axis represents the true severity and the y-axis represents the regression-predicted severity.

In your part2.txt, please include the following

1.	The list of features you used and your reasoning for including each of those features.
2.	A 1-2 sentence summary of your r^2, mean squared error, and scatter plot.
3.	A 3-5 sentence answer to the question “Why do you believe the linear regression performs so poorly?”
4.	2-3 sentences suggesting an approach to modeling that would avoid the biggest issue(s) you noticed and a justification for why you think your suggested approach might avoid the problems that the ordinary linear regression does. 
5.	If you have time, you are welcome to experiment with an implementation of your proposed model. If you do this, please include your code at the end of your part2.py/ipynb file. The predictions.csv file contains out-of-sample data and a blank severity column you can try your data processing and model on.
