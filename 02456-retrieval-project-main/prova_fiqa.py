""" 
Compare the performance of TFIDF and BM25 retrievers on the FiQA validation dataset
by counting queries that have at least one relevant document in the top 10 retrieved documents. 
"""

from time import perf_counter

from src.data_utils.corpus import Corpus, get_queries
from src.retrievers.bm25 import BM25
from src.retrievers.tf_idf import TFIDF


corpus = Corpus(dataset_name='fiqa', base_dir='retrieval_data')
documents = corpus.all_documents
queries = get_queries(corpus, split='validation')
texts = [query.text for query in queries]

print (f'texts: {len(texts)}, queries: {len(queries)}')

for name, class_ in [('TFIDF', TFIDF), ('BM25', BM25)]:
    print(f'Running {name}...')
    start_time = perf_counter()
    retriever = class_(documents=documents)
    scores = retriever.Lookup(texts,10)
    assert len(scores) == len(queries)



    found = 0
    for query, score in zip(queries, scores):
        top10 = [doc.GetId() for doc in score]
        assert len(top10) == 10 and len(set(top10)) == 10

        correct = []
        for doc_id in query.relevant_document_ids:
            if doc_id in top10:
                correct.append(doc_id)

        if correct:
            found += 1  # Counting each query once even if more than one relevant document is found in the top 10

        print(query.id, '|', query.text)
        print('Relevant:', query.relevant_document_ids)
        print('Found:', correct)    
        print('Top 10:', top10)
        print('---')

    tot_time = perf_counter() - start_time
    print(f'{name} found {found}/{len(queries)} queries with at least one relevant document in the top 10.')
    print(f'{name} took {tot_time:.2f} seconds to run.')


    del retriever

