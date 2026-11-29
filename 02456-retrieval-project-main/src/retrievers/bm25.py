from scipy.sparse import lil_matrix

from collections import Counter
from math import log

from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b

        self.document_lengths, self.avg_document_length = self.GetDocumentLengths()
        self.bm25_matrix = self.GetDocumentsTFIDFVectors()
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())

    def GetInverseDocumentFrequencies(self):
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        n_documents = len(self.index.GetDocuments())
        idf = {}
        for term, docs_with_term in self.df.items():
            idf[term] = log((n_documents + 1) / (docs_with_term + 0.5))
        return idf

    def _document_weights(self, counts):
        weights = {}

        if not counts:
            return weights

        lenght = sum(counts.values())
        length_ratio = lenght / self.avg_document_length
        length_factor = (1 - self.b) + self.b * length_ratio

        for term, count in counts.items():
            num = count * (self.k1 + 1)
            den = count + self.k1 * length_factor
            weights[term] = self.idf[term] * num / den
            
        return weights

    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores