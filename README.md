# Decoding the Rhythms of Emotion

Text mining project on genre classification from song lyrics and sentiment analysis across genres.

## Project files

- `dataset/`: training data, unlabeled test data, and the sample submission template.
- `notebooks/EDA.ipynb`: data quality, class balance, lyric structure, and descriptive exploration.
- `notebooks/Preprocessing.ipynb`: cleaning choices and preprocessing comparisons; writes the intermediate pickle used below.
- `notebooks/Transformer_FineTune.ipynb`: fine-tunes DistilRoBERTa on the lyrics (GPU recommended) and saves its scores to `../tmp/` for the genre classifier.
- `notebooks/Genre_Classification.ipynb`: model selection, assessment, error analysis, and test predictions.
- `notebooks/Sentiment_Analysis.ipynb`: sentiment (VADER) and emotion (pretrained transformer) scoring, compared by genre, release period, popularity and artist.
- `utils/`: shared cleaning and sentiment functions.
- `submissions/submission.csv`: generated genre predictions aligned to the sample submission IDs.

## Run order

The train and test CSVs use Git LFS. After cloning, run `git lfs install` and `git lfs pull` before opening the notebooks.

Run notebooks from the `notebooks/` directory in this order:

1. `EDA.ipynb`
2. `Preprocessing.ipynb` (creates `../tmp/preprocessed_data.pickle`)
3. `Transformer_FineTune.ipynb` (creates `../tmp/finetune_distilroberta.npz`; about an hour on a laptop GPU)
4. `Genre_Classification.ipynb` (creates `../tmp/embeddings_mpnet.npz` on its first run)
5. `Sentiment_Analysis.ipynb` (creates `../tmp/sentiment_scores.pickle` and `../tmp/emotion_scores.pickle`; emotion scoring takes about 15 minutes on a GPU)

The intermediate `tmp/` folder is ignored by Git; regenerate it by running the notebooks in order. Once the two `.npz` files exist, `Genre_Classification.ipynb` loads them and runs without a GPU; without the transformer scores it falls back to the TF-IDF + embedding model. The notebooks use pandas, NumPy, scikit-learn, NLTK, Matplotlib, and Seaborn; the transformer steps also need PyTorch (CUDA build) and Hugging Face `transformers`.

## Modeling notes

The classifier uses only the lyrics and the song title. Artist, featured artists, release year and views are excluded from genre prediction as data leakage, they are used in the sentiment analysis instead.

The model adds the scores of two models. The first is a LinearSVC on six branches (word TF-IDF with chi-squared selection, character n-grams, title, chorus, verse, and lyric-style statistics) plus frozen MPNet sentence embeddings. The second is DistilRoBERTa fine-tuned on the lyrics. Per-genre score offsets are applied on top. All choices are made on an inner split; the outer holdout is used once for assessment (Macro-F1 0.632, up from 0.590 for the TF-IDF model alone).
