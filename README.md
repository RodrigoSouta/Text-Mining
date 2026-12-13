# Decoding the Rhythms of Emotion

Text mining project on genre classification from song lyrics and sentiment analysis across genres.

## Project files

- `dataset/`: training data, unlabeled test data, and the sample submission template.
- `notebooks/EDA.ipynb`: data quality, class balance, lyric structure, and descriptive exploration.
- `notebooks/Preprocessing.ipynb`: cleaning choices and preprocessing comparisons; writes the intermediate pickle used below.
- `notebooks/Genre_Classification.ipynb`: model selection, assessment, error analysis, and test predictions.
- `notebooks/Sentiment_Analysis.ipynb`: sentiment scoring and comparisons by genre, time, and popularity.
- `utils/`: shared cleaning and sentiment functions.
- `submissions/submission.csv`: generated genre predictions aligned to the sample submission IDs.

## Run order

The train and test CSVs use Git LFS. After cloning, run `git lfs install` and `git lfs pull` before opening the notebooks.

Run notebooks from the `notebooks/` directory in this order:

1. `EDA.ipynb`
2. `Preprocessing.ipynb` (creates `../tmp/preprocessed_data.pickle`)
3. `Genre_Classification.ipynb`
4. `Sentiment_Analysis.ipynb`

The intermediate `tmp/` folder is ignored by Git; regenerate it by running preprocessing before classification. The notebooks use pandas, NumPy, scikit-learn, NLTK, Matplotlib, and Seaborn.

## Modeling notes

The classifier uses only the lyrics and the song title. Artist, featured artists, release year and views are excluded from genre prediction as data leakage, they are used in the sentiment analysis instead.

Model combines six branches (word TF-IDF with chi-squared selection, character n-grams, title, chorus, verse, and lyric-style statistics) with a LinearSVC and per-genre score offsets. All choices are made on an inner split; the outer holdout is used once for assessment (Macro-F1 0.590).
