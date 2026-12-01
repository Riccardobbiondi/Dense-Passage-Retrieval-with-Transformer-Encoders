''' 
    Load the datasets (FiQA, SQuAD) from HuggingFace datasets library for the retrieval task.
    Datasets are downloaded and stored in the base_dir folder.
'''


from datasets import load_dataset

# Fixing the FiQA dataset to use always the same version of the dataset
FIQA_REVISION = "ec747e0a5aa49ab02f997236c9fd069cf51cc6dc"

# Fixing the SQuAD dataset to use always the same version of the dataset
SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"




def get_fiqa_passages(base_dir: str):
    # Load the FiQA passages dataset from HuggingFace datasets library
    # Return a dataset with one candidate passage per row in the 'doc' column

    ds = load_dataset(
        "vibrantlabsai/fiqa", 
        "corpus", 
        split="corpus",
        cache_dir=base_dir,     # Where I store the data on my computer
        revision=FIQA_REVISION
        )
    return ds


def get_fiqa_dataset(base_dir: str):
    # Load the FiQA questions and their reference answers from HuggingFace datasets library
    # Return a datasetDict with the train, validation and test splits of the questions and answers

    ds = load_dataset(
        "vibrantlabsai/fiqa", 
        "main", 
        revision=FIQA_REVISION,
        cache_dir=base_dir
        )
    return ds

def get_squad_dataset(base_dir: str):
    # Load the SQuAD questions and their reference answers from HuggingFace datasets library
    # Return a datasetDict with the train and validation splits
    # Each row with question, source passage and answer(s)

    ds = load_dataset(
        "rajpurkar/squad", 
        "plain_text",
        revision=SQUAD_REVISION,
        cache_dir=base_dir
        )
    return ds