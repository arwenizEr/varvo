"""LangChain's own vector store tests, run against Varvo: pytest adapters/langchain-varvo/tests"""
import tempfile

import pytest
from langchain_tests.integration_tests import VectorStoreIntegrationTests

from langchain_varvo import VarvoVectorStore


class TestVarvoStandard(VectorStoreIntegrationTests):
    @pytest.fixture()
    def vectorstore(self):
        vs = VarvoVectorStore.open(tempfile.mkdtemp() + "/s", self.get_embeddings())
        yield vs
        vs.close()
