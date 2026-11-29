import os
import shutil
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk
from src.data_utils.download_retrieval_datasets import (
    get_fiqa_passages, 
    get_fiqa_dataset, 
    get_squad_dataset
)


from src.data_utils.query import Query


def build_passage_catalog(dataset_name, texts):

    # Create a catalog with unique document id for each passage in the dataset
    # Two dictionaries: one mappind id to text and the other text to id
    # Useful for retrivial tasks in both directions

    id_to_text = {}
    text_to_id = {}

    for text in texts:
        if text.strip() and text not in text_to_id:
            doc_id = f"{dataset_name}-d{len(id_to_text)}"
            id_to_text[doc_id] = text
            text_to_id[text] = doc_id

    return id_to_text, text_to_id

def make_query(dataset_name, split, row_number, row_content, text_to_id):

    if dataset_name == 'fiqa':
        query_id = f"fiqa-{split}-{row_number}"
        query_text = row_content['ground_truths']

    elif dataset_name == 'squad':
        query_id = row_content['id']
        query_text = [row_content['context']]

    else:
        raise ValueError(f"Dataset {dataset_name} not supported.")


    doc_ids = []

    for text in query_text:
        if not text.strip():
            continue

        if text not in text_to_id:
            raise ValueError(f"Text not found in catalog for query: {query_id}")

        doc_id = text_to_id[text]
        if doc_id not in doc_ids:
            doc_ids.append(doc_id)
    
    if not doc_ids:
        return None

    return Query(row_content['question'], query_id, doc_ids)


                    
        

class Corpus:

    def __init__(self, dataset_name: str, base_dir: str):

        self.dataset_name = dataset_name

        # local cache from HuggingFace datasets
        cache = str(Path(base_dir) / "hf")

        # Load the dataset and build the passage catalog + set the relevant passage column name    
        if dataset_name == 'fiqa':
            raw = get_fiqa_dataset(base_dir=cache)
            texts = get_fiqa_passages(base_dir=cache)['doc']
            source_column = 'ground_truths'

        elif dataset_name == 'squad':
            raw = get_squad_dataset(base_dir=cache)
            texts = (text for table in raw.values() for text in table['context'])
            source_column = 'context'

        else:
            raise ValueError(f"Dataset {dataset_name} not known. Options are ['squad', 'fiqa']")

        # Build the passage catalog and the mapping from text to id
        self.passages, text_to_id = build_passage_catalog(dataset_name, texts)

        self.ds = DatasetDict()     # cleaned dataset with query_id and document_id columns
        self.relevant_ids = {}      # ground truth relevant passage ids per split
        self.skipped_queries = {}   # number of queries skipped per split due to missing relevant passages

        # Prepare (clean) the dataset for each split and store it in self.ds
        for split, table in raw.items():
            prepared = self.__prepare_split(split, table, text_to_id, source_column)
            self.ds[split] = prepared
            self.skipped_queries[split] = len(table) - len(prepared)    # Track how many queries were skipped

        """ if not os.path.exists(f'{base_dir}/{self.dataset_name}'):
            raw_data_dir = f'{base_dir}/raw'
            os.makedirs(raw_data_dir, exist_ok=True)
            # load and process data
            self.ds = self.__load_data(base_dir=raw_data_dir)
            self.__rename_columns()
            self.relevant_ids = self.__assign_ids()
            os.makedirs(f'{base_dir}/{self.dataset_name}', exist_ok=True)
            DatasetDict(self.ds).save_to_disk(f'{base_dir}/{self.dataset_name}')
            print(f'Saved {self.dataset_name} dataset to path {base_dir}/{self.dataset_name}.')
            shutil.rmtree(f'{base_dir}/raw')
        else:
            self.ds = load_from_disk(f'{base_dir}/{self.dataset_name}') """


    @property
    def train(self):
        return self.ds.get('train', None)
    
    @property
    def val(self):
        return self.ds.get('validation', None)

    @property
    def test(self):
        return self.ds.get('test', None)

    @property
    def all_documents(self):

        return Dataset.from_dict({
            'text': [[text] for text in self.passages.values()],
            'document_id': [[doc_id] for doc_id in self.passages],
        })


        """ train_text, train_ids = list(self.train['text']), list(self.train['document_id'])
        val_text, val_ids =     list(self.val['text']), list(self.val['document_id'])
        
        all_text = train_text + val_text
        all_ids = train_ids   + val_ids

        if self.test is not None:
            test_text, test_ids = list(self.test['text']), list(self.test['document_id'])
            all_text += test_text
            all_ids  += test_ids

        return Dataset.from_dict({'text': all_text,
                                  'document_id': all_ids}) """


    def __prepare_split(self, split, table, text_to_id, source_column):
        kept_rows = []
        query_ids = []
        document_ids = []
        pos_texts = []

        for i, row in enumerate(table):
            query = make_query(self.dataset_name, split, i, row, text_to_id)
            if query is None:
                continue
            if query.id in self.relevant_ids:
                raise ValueError(f"Query {query.id} duplicated")

            ids = query.relevant_document_ids
            self.relevant_ids[query.id] = ids
            kept_rows.append(i)
            query_ids.append(query.id)
            document_ids.append(ids)
            pos_texts.append([self.passages[doc_id] for doc_id in ids])

        prepared = table.select(kept_rows).remove_columns(source_column)
        prepared = prepared.add_column("text", pos_texts)
        prepared = prepared.add_column("query_id", query_ids)
        prepared = prepared.add_column("document_id", document_ids)

        return prepared
        








    
    """ def __load_data(self, base_dir) -> dict[Dataset]:
        assert self.dataset_name in ['squad', 'fiqa'], f'Dataset {self.dataset_name} not supported. Options are ["squad", "fiqa"]'
        
        if self.dataset_name == 'fiqa':
            ds = get_fiqa_dataset(base_dir)

        elif self.dataset_name == 'squad':
            ds = get_squad_dataset(base_dir)

        return {key: ds[key] for key in ds.keys()}

    def __rename_columns(self) -> dict[Dataset]:
        column_mapping = {'fiqa':  'ground_truths',
                          'squad': 'context'
                         }
        
        for key in self.ds:
            self.ds[key] = self.ds[key].rename_column(column_mapping[self.dataset_name], 'text')
        return self.ds

    def __assign_ids(self):
        q_id_counter = 0
        doc_id_counter = 0
        relevant_document_ids = {}

        for key in self.ds:
            query_ids = []
            document_ids = []
            for i in range(len(self.ds[key])):
                query_ids.append(f'q{q_id_counter}')
                documents = self.ds[key]['text'][i]
                relevant_ids = []
                for doc in documents:
                    relevant_ids.append(f'doc{doc_id_counter}')
                    doc_id_counter += 1
                
                document_ids.append(relevant_ids)
                
                relevant_document_ids[f'q{q_id_counter}'] = relevant_ids
                q_id_counter += 1
                
            self.ds[key] = self.ds[key].add_column('query_id', query_ids)
            self.ds[key] = self.ds[key].add_column('document_id', document_ids)

        return relevant_document_ids """

def get_passages(corpus: Corpus) -> dict[str, str]:
        return corpus.passages

def get_queries(corpus: Corpus, split: str) -> list[Query]:
    if split not in corpus.ds:
        raise ValueError(f"Split {split} not found in dataset. Available splits: {list(corpus.ds)}")

    columns = ['question', 'query_id', 'document_id']
    rows = corpus.ds[split].select_columns(columns)
    queries = []

    for row in rows:
        query = Query(row['question'], row['query_id'], row['document_id'])
        queries.append(query)

    return queries


def get_train_pairs(corpus: Corpus) -> list[tuple[str, str, str, str]]:
    train_pairs = []
    passages = get_passages(corpus)

    for query in get_queries(corpus, 'train'):
        for doc_id in query.relevant_document_ids:
            passage_text = passages[doc_id]
            train_pairs.append((query.id, query.text, doc_id, passage_text))

    return train_pairs
