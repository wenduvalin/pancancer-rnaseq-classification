# Pan-Cancer Classification from RNA-Seq Gene Expression

## Project Objective

This project classifies five types of cancer (BRCA, KIRC, COAD, LUAD, PRAD) using RNA-Seq gene expression data. Each patient sample has more than 20,000 gene expression values, which is a lot more features than samples. That kind of high dimensionality makes classification tricky, since models can easily overfit or get confused by irrelevant genes. The goal was to build a pipeline that reduces this complexity in a sensible way and still classifies patients correctly, while also identifying which genes seem most useful for telling cancer types apart.

## Dataset

The data comes from the Gene Expression Cancer RNA-Seq dataset, available through the UCI Machine Learning Repository. It contains 801 patients and 20,531 genes per patient, with five possible cancer types as labels.

Because the raw files are around 200 MB, I did not include them here. Instructions on how to download them and where to place them are in `data/README.md`.

## Methodology

The overall workflow goes like this:

1. **Exploratory data analysis.** Before doing anything else, I looked at class balance, the distribution of gene expression values, and how variance is spread across genes.
2. **Preprocessing.** Genes with almost no variance across patients were removed, since they carry no useful information for classification. The remaining genes were standardized so that all features are on a comparable scale.
3. **Dimensionality reduction for exploration.** I used PCA, LDA and t-SNE to visualize the data in two dimensions and get a sense of how separable the classes are. These were used only to explore the data, not as inputs to the final models.
4. **Feature selection.** Since not every gene is useful for distinguishing cancer types, I combined a few different criteria (statistical tests, mutual information, and feature importance from a Random Forest) to rank genes and keep only the most relevant ones. This step tries to identify genes that are actually informative rather than just reducing dimensions blindly.
5. **Final dimensionality reduction.** PCA was applied again, this time over the selected genes, to build a more compact feature space for the models.
6. **Unsupervised validation.** Before jumping into supervised learning, I checked whether clustering algorithms (KMeans, Gaussian Mixture Models, and Hierarchical Clustering) could recover the same groups as the real cancer type labels, without ever seeing those labels. This is a way of confirming that the reduced data actually contains meaningful structure.
7. **Classification.** Finally, I trained and compared several classifiers: logistic regression with L1 and L2 regularization, Naive Bayes, SVM, a small neural network (MLP), and Random Forest. Each model was evaluated with cross-validation and on a held-out test set.

I also looked at how the regularization strength affects logistic regression, to understand the tradeoff between underfitting and overfitting in this dataset.

## Results

Overall, cancer type turned out to be strongly reflected in the gene expression data. Most classifiers reached very high accuracy on the test set, and the unsupervised clustering algorithms recovered groups that lined up closely with the actual cancer types, which suggests the classes are genuinely well separated rather than being an artifact of the classifiers.

Regularization also behaved as expected: too much penalization hurts accuracy, but past a certain point, increasing or decreasing the regularization strength barely changes the result. This indicates the selected features form a fairly stable and well-conditioned space for classification.

### PCA Projection

![PCA Projection](images/pca_analysis.png)

### Clustering Analysis

![Clustering](images/clustering_results.png)


### Selected Features

![Features](images/feature_selection.png)
## Technologies Used

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, SciPy, and pytest for testing.

## Repository Structure

```
pancancer-rnaseq-classification/
├── README.md
├── requirements.txt
├── docs/
│   └── methodology.md
├── data/
│   └── README.md
├── notebooks/
│   └── 01_eda_and_analysis.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── clustering.py
│   ├── modeling.py
│   └── visualization.py
├── tests/
├── models/
└── images/
```

## Installation

```bash
git clone <repo-url>
cd pancancer-rnaseq-classification
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset following the instructions in `data/README.md` and place `data.csv` and `labels.csv` inside the `data/` folder.

## Usage

```python
from src import config, data_loader, preprocessing, feature_selection, modeling

X, y = data_loader.cargar_datos(config.DATA_PATH, config.LABELS_PATH)

X_scaled, y_enc, label_encoder, scaler, genes = preprocessing.preprocesar_datos(X, y)
X_selected, biomarkers, scores, idx = feature_selection.seleccionar_caracteristicas(X_scaled, y_enc, genes)

X_train, X_test, y_train, y_test = preprocessing.particionar_datos(X_selected, y_enc)
resultados, mejor = modeling.entrenar_clasificadores(X_train, X_test, y_train, y_test, label_encoder)
```

You can also open `notebooks/01_eda_and_analysis.ipynb` to go through the whole analysis with plots and explanations included.

## Running the tests

```bash
pytest
```

The tests use small synthetic datasets so they run quickly, and check that the main functions behave correctly rather than testing exact numbers from the real dataset.

## Limitations

- Some preprocessing steps (like feature selection) are fit on the full dataset before splitting into train and test. This means the reported test performance is probably a bit optimistic compared to a stricter setup where these steps are fit only on the training data.
- With 801 samples, the dataset is fairly small for genomic data, and there is no independent cohort to validate the results on.
- The genes identified here are candidates based on statistical relevance, not clinically validated biomarkers.
- There is some class imbalance between cancer types, which is only partially addressed by using macro-averaged metrics.

## Future Improvements

- Build a small interactive demo to test predictions on new samples.
- Add SHAP values to better explain individual predictions.
- Validate the pipeline on an independent RNA-Seq dataset.
- Set up continuous integration to run the tests automatically.

## References

- Weinstein, J. N. et al. (2013). *The Cancer Genome Atlas Pan-Cancer analysis project.* Nature Genetics.
- UCI Machine Learning Repository, Gene Expression Cancer RNA-Seq Data Set.
- van der Maaten, L., & Hinton, G. (2008). *Visualizing data using t-SNE.* JMLR.

## Author

Wendy Elizabeth Guzmán Orta

Data Science Engineering Student

Universidad Iberoamericana
