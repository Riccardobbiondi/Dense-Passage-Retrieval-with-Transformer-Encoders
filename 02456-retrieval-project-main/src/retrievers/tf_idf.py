from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix
import re
from collections import Counter
from math import log





class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)

        self.df = Counter()
        self.document_lengths = {}

        for document in self.index.GetDocuments():
            counts = self.GetDocumentTermCounts(document)
            self.df.update(counts.keys())
            self.document_lengths[document] = sum(counts.values())

        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        output = re.findall(r'[^\W_]+', text.lower())

        return output
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        output = list(dict.fromkeys(self.PreprocessText(query)))

        return output

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        output = self.GetQueryVocabulary(document.GetText())
        return output
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        """ processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts) """

        corpus_vocabulary = set(self.df)

        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        output = dict(self.df)
        return output
    

    def _document_weights(self, counts: Counter) -> dict[str, float]:
        weights = {}
        max_freq = max(counts.values(), default=1)

        for term, count in counts.items():
            tf = count / max_freq
            idf = self.idf[term]
            weights[term] = tf * idf

        return weights
    
       
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        n_documents = len(self.index.GetDocuments())
        idf = {}

        for term, docs_with_term in self.df.items():
            idf[term] = log(n_documents / docs_with_term)

        return idf





    def GetDocumentTermCounts(self, document: Document) -> Counter:
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        output = Counter(self.PreprocessText(document.GetText()))
        return output


    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        for doc_idx, document in enumerate(self.index.GetDocuments()):
            counts = self.GetDocumentTermCounts(document)
            weights = self._document_weights(counts)

            for term, weight in weights.items():
                if weight != 0:
                    term_idx = self.term_to_index[term]
                    tfidf_matrix[doc_idx, term_idx] = weight
            
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        for query_idx, query in enumerate(queries):
            counts = Counter(self.PreprocessText(query))
            for term, count in counts.items():
                if term in self.term_to_index:
                    term_idx = self.term_to_index[term]
                    query_vector[query_idx, term_idx] = count

        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    