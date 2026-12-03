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
    ds = load_dataset(
        "vibrantlabsai/fiqa", 
        "corpus", 
        split="corpus",
        cache_dir=base_dir,     
        revision=FIQA_REVISION
        )
    return ds


def get_fiqa_dataset(base_dir: str):   
    ds = load_dataset(
        "vibrantlabsai/fiqa", 
        "main", 
        revision=FIQA_REVISION,
        cache_dir=base_dir
        )
    return ds

def get_squad_dataset(base_dir: str):
    ds = load_dataset(
        "rajpurkar/squad", 
        "plain_text",
        revision=SQUAD_REVISION,
        cache_dir=base_dir
        )
    return ds